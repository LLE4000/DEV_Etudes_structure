# -*- coding: utf-8 -*-
"""La MIGRATION des notes de soudures, version 1 → version 2 (``acier/soudures/migration.py``, 04/12/2026), sur de
VRAIES notes de la version 1 : tests/donnees/soudures_v1/, faites avec le code d'AVANT (révision 8fdd7c2, extraite par
« git archive ») par tests/donnees/soudures_v1/fabriquer_v1.py — les gestes de l'écran d'alors (nouvel_etat, modifier),
l'enveloppe .stab du site (site/web/js/notes.js), et le fichier JSON de l'écran Streamlit (etat.vers_json). Les résultats
du moteur d'alors sont figés à côté (resultats_v1.json).

1. chaque note v1 se LIT (par le moteur et par l'écran du site), passe en version 2, et chaque cas garde sa CONVENTION
   D'ORIGINE (``origine`` : version 1, les conventions qui le touchent — écrites ICI, cas par cas) ;
2. AUCUNE clé n'est perdue : chaque chemin de l'état v1 existe dans l'état migré, avec la même valeur (hors ``version``) ;
3. les résultats RECALCULÉS selon la version 2, face à ceux d'alors (le tableau « avant → après ») : ceux que les
   constats changent changent (doublon, compression, cercle, tronçon seul, segment oblique), les autres restent au bit ;
4. une note de la version 2 n'est pas re-migrée ; enregistrée puis relue, elle est identique ; une version plus récente
   que le moteur ou illisible est refusée ; la très vieille clé « cordons » des cordons libres est convertie et nommée.

Lancement : python3 tests/test_soudures_migration.py
"""
import copy
import json
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import migration as MG  # noqa: E402
from api_web import soudures as S  # noqa: E402

OK, KO = [], []
DOSSIER = os.path.join(RACINE, "tests", "donnees", "soudures_v1")


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def pres(a, b, rel=1e-9, ab=0.0):
    return a is not None and b is not None and abs(a - b) <= max(rel * max(abs(a), abs(b)), ab)


def etat_v1(fichier):
    """L'état de soudures d'un fichier figé : la note d'un .stab (``note.etat``), ou le fichier Streamlit tel quel."""
    d = json.load(open(os.path.join(DOSSIER, fichier), encoding="utf-8"))
    if fichier.endswith(".stab"):
        assert d["format"] == "stab" and d["note"]["module"] == "soudures"
        return d["note"]["etat"]
    return d


def chemins(x, base=()):
    """Les chemins de toutes les feuilles d'un JSON (clés de dictionnaire, indices de liste) et leur valeur."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(chemins(v, base + (k,)))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(chemins(v, base + (i,)))
        return out
    return {base: x}


ANCIENS = json.load(open(os.path.join(DOSSIER, "resultats_v1.json"), encoding="utf-8"))
T = MG.TOUJOURS
# les conventions de la version 1 qui touchent chaque cas, écrites ici (cas par cas, d'après ses données)
ATTENDUES = {
    "doublon.stab": [T + (MG.DOUBLONS,)],
    "compression.stab": [T],
    "tube.stab": [T + (MG.CERCLE,), T + (MG.ESPACEMENT, MG.CERCLE)],
    "arcs.stab": [T + (MG.ARCS, MG.ESPACEMENT), T + (MG.LIGNE_OBLIQUE,)],
    "gabarits.stab": [T, T + (MG.ESPACEMENT,), T + (MG.COINS, MG.PLEINE_TUBE), T, T],
    "streamlit.json": [T, T],
}

# ====================================================================== 1. lecture, version, convention d'origine
print("=== 1. Les notes v1 se lisent, passent en version 2, gardent leur convention d'origine ===")
migres = {}
for f, attendues in ATTENDUES.items():
    v1 = etat_v1(f)
    e_moteur = ET.depuis_json(json.dumps(v1))
    e_site = S.normaliser(copy.deepcopy(v1))
    migres[f] = (v1, e_site)
    convs = [tuple(c.get("origine", {}).get("conventions", [])) for c in e_site["cas"]]
    chk(f"{f} : version {v1.get('version', 1)} → {e_site['version']} (moteur et écran) ; {len(v1['cas'])} cas, origine « version 1 » et "
        f"les conventions qui les touchent", v1.get("version", 1) == 1 and e_site["version"] == 2 and e_moteur["version"] == 2
        and all(c["origine"]["version"] == 1 for c in e_site["cas"]) and convs == [tuple(a) for a in attendues]
        and [c["origine"] for c in e_moteur["cas"]] == [c["origine"] for c in e_site["cas"]], convs)
    chk(f"{f} : le référentiel d'alors figé (édition 2005 + AC:2009, ANB)", all(c["referentiel"] == {"edition": "2005", "annexe": "ANB"} for c in e_site["cas"]),
        [c.get("referentiel") for c in e_site["cas"]])

# ====================================================================== 2. aucune clé perdue
print("\n=== 2. Aucune clé perdue ===")
for f, (v1, e2) in migres.items():
    a, b = chemins(v1), chemins(e2)
    perdus = [k for k in a if k != ("version",) and (k not in b or b[k] != a[k])]
    ajoutes = sorted({"/".join(map(str, k[2:4])) if k[2] == "methode" else str(k[2]) for k in b if k not in a and k[0] == "cas"})
    autres = [k for k in b if k not in a and k[0] != "cas"]
    chk(f"{f} : chaque chemin de la note v1 est dans la note migrée, même valeur ({len(a)} chemins) ; ajoutés : {', '.join(ajoutes)}",
        not perdus and not autres and set(ajoutes) <= {"origine", "referentiel", "methode/plafond_compression"}, (perdus[:5], ajoutes, autres))

# ====================================================================== 3. avant → après
print("\n=== 3. Les résultats recalculés selon la version 2, face à ceux d'alors ===")
tableau = []


def apres(f, i):
    return ET.verifier(migres[f][1]["cas"][i])


def avant(f, i):
    return ANCIENS["fichiers"][f][i]


r, a = apres("doublon.stab", 0), avant("doublon.stab", 0)
tableau.append(("doublon (deux copies)", a, r))
chk("doublon : 63,31 % « ok » (v1) → « à corriger », sans taux", a["statut"] == "ok" and pres(a["taux_max"], 0.633060, 1e-6)
    and r["statut"] == ET.A_CORRIGER and r["taux_max"] is None, (a["taux_max"], r["statut"]))
r, a = apres("compression.stab", 0), avant("compression.stab", 0)
q = 5.0 * 376.2e3 / (2 * 5.0 * 190.0)                  # |q_x| = |q_z| = a·F/A : 990 N/mm sur chaque ligne
sig = 2.0 * q / (math.sqrt(2.0) * 5.0)                 # σ⊥ = (q_z − q_x)/(a√2) = −280,01 N/mm², τ⊥ = 0
tableau.append(("gorge comprimée", a, r))
chk(f"gorge comprimée (N −376,2 ; V_x +376,2) : 108,03 % « nok » (|σ⊥|/259,2) → {100 * sig / 360:.4f} % conforme (σ_c = |σ⊥|/360 seul)",
    a["statut"] == "nok" and pres(a["taux_max"], sig / 259.2, 1e-9) and r["statut"] == ET.CONFORME and pres(r["taux_max"], sig / 360.0, 1e-9),
    (a["taux_max"], r["taux_max"], sig))
r, a = apres("tube.stab", 0), avant("tube.stab", 0)
tableau.append(("CHS 88,9 en torsion", a, r))
chk("CHS 88,9 × 8, a 4, T 10,25 kN·m : 100,74 % « nok » (24 cordes) → 99,3113 % conforme (l'anneau exact)",
    a["statut"] == "nok" and pres(a["taux_max"], 1.007397, 1e-6) and r["statut"] == ET.CONFORME and pres(r["taux_max"], 0.993113, 1e-6),
    (a["taux_max"], r["taux_max"]))
r, a = apres("tube.stab", 1), avant("tube.stab", 1)
tableau.append(("CHS, un tronçon de 40 mm", a, r))
chk("CHS, un tronçon de 40 mm, V_z 1 kN : « ok » 3,76 % avec « DÉPASSÉ » (v1) → « à vérifier » 3,7588 % (secteur unique, ambiance)",
    a["statut"] == "ok" and any("DÉPASSÉ" in m for m in a["messages"]) and r["statut"] == ET.A_VERIFIER and pres(r["taux_max"], 0.037588, 1e-4),
    (a, r["statut"], r["taux_max"]))
r, a = apres("arcs.stab", 1), avant("arcs.stab", 1)
l = math.hypot(100.0, 100.0) - 10.0
eta = math.sqrt(2.0) * (6.0 * math.sqrt(2.0) * 1e6 / l ** 2) / (5.0 * 360.0)
tableau.append(("segment oblique, M ⟂", a, r))
chk(f"segment oblique (0 ; 0) → (100 ; 100), M_x 1, M_y −1 : 77,20 % (v1, le double) → {100 * eta:.2f} % = √2·(6·|M|/l²)/(a·360)",
    pres(a["taux_max"], 2 * eta, 1e-6) and pres(r["taux_max"], eta, 1e-9), (a["taux_max"], r["taux_max"], eta))
r, a = apres("arcs.stab", 0), avant("arcs.stab", 0)
tableau.append(("arcs (cordes de 15° en v1)", a, r))
chk("des arcs : le résultat change (les cordes de 15° deviennent l'arc exact), la convention « arcs en cordes de 15° » est nommée",
    not pres(a["taux_max"], r["taux_max"], 1e-6) and MG.ARCS in migres["arcs.stab"][1]["cas"][0]["origine"]["conventions"], (a["taux_max"], r["taux_max"]))
inchanges = [("gabarits.stab", 0, "console C3"), ("gabarits.stab", 3, "recouvrement long C1"), ("gabarits.stab", 4, "bout à bout C7 (ELS)"),
             ("streamlit.json", 0, "console C3 (Streamlit)"), ("streamlit.json", 1, "gousset C4 (Streamlit)")]
for f, i, nom in inchanges:
    r, a = apres(f, i), avant(f, i)
    tableau.append((nom, a, r))
    chk(f"{nom} : aucune convention changée ne le touche — même taux au bit près ({100 * a['taux_max']:.4f} %)",
        pres(r["taux_max"], a["taux_max"], 1e-12), (a["taux_max"], r["taux_max"]))
r, a = apres("gabarits.stab", 2), avant("gabarits.stab", 2)
tableau.append(("SHS à pleine pénétration", a, r))
chk("SHS à pleine pénétration : la paroi en trois contours (v1 : une ligne moyenne) — le taux change, la convention est nommée",
    not pres(a["taux_max"], r["taux_max"], 1e-6) and MG.PLEINE_TUBE in migres["gabarits.stab"][1]["cas"][2]["origine"]["conventions"],
    (a["taux_max"], r["taux_max"]))
print("\n  cas | avant (v1) | après (v2)")
for nom, a, r in tableau:
    av = f"{a['statut']} {100 * a['taux_max']:.4f} %" if a["taux_max"] is not None else a["statut"]
    ap = f"{r['statut']} {100 * r['taux_max']:.4f} %" if r["taux_max"] is not None else r["statut"]
    print(f"  {nom} | {av} | {ap}")
rr = ET.verifier(migres["doublon.stab"][1]["cas"][0])
chk("le résultat porte l'origine (l'écran peut dire « recalculée selon la version 2 ») ; un cas neuf n'en a pas",
    rr["origine"]["version"] == 1 and ET.verifier(ET.nouveau_cas("C3"))["origine"] is None, rr["origine"])

# ====================================================================== 4. idempotence, refus, très vieille clé
print("\n=== 4. Idempotence, aller-retour, refus ===")
e2 = migres["arcs.stab"][1]
e3 = ET.depuis_json(ET.vers_json(e2))
chk("une note de la version 2 n'est pas re-migrée ; enregistrée puis relue, elle est IDENTIQUE", e3 == e2, None)
neuf = ET.depuis_json(ET.vers_json(ET.nouvel_etat()))
chk("une note neuve (version 2) : aucune origine", neuf["version"] == 2 and all("origine" not in c for c in neuf["cas"]), neuf["cas"][0].keys())
for v, quoi in ((3, "plus récente que ce moteur"), ("2", "illisible"), (0, "illisible")):
    d = copy.deepcopy(migres["doublon.stab"][0])
    d["version"] = v
    try:
        ET.depuis_json(json.dumps(d))
        refus = None
    except ValueError as x:
        refus = str(x)
    chk(f"version {v!r} : refusée ({quoi})", refus is not None and quoi in refus, refus)
vieux = {"cas": [{"nom": "S1", "config": "C8", "params": {"cordons": [{"x1": 0.0, "y1": -100.0, "x2": 0.0, "y2": 100.0, "a": 5.0, "cote": 1}],
                                                            "xR": 0.0, "yR": 0.0, "zR": 0.0},
                  "efforts": {"Vy": -50.0}, "methode": {"mode": "eurocode", "ec": "directionnelle"}}]}
ev = ET.depuis_json(json.dumps(vieux))
chk("la très vieille clé « cordons » (des segments, l'écran Streamlit d'avant les arcs ; note écrite à la main) : convertie en « elements », "
    "convention nommée", "cordons" not in ev["cas"][0]["params"] and len(ev["cas"][0]["params"]["elements"]) == 1
    and MG.CORDONS in ev["cas"][0]["origine"]["conventions"], ev["cas"][0]["params"].keys())

# ====================================================================== 5. la NATURE de chaque convention (lot DH, étape 3, P7)
# (décision du bureau du 17/12/2026) chaque convention de la version 1 est classée « calcul » (la note la cite) ou « affichage »
# (le statut, l'écriture du taux, le nom d'une clé du fichier : la note ne la cite pas) — EXPLICITEMENT, constante par
# constante : une convention nouvelle sans nature rougit. Leurs textes sont FIGÉS (une note enregistrée les garde) : copie
# NOMMÉE ici, comparée au texte exact.
TEXTES_FIGES = {
    "PLAFOND": "plafond |σ⊥| ≤ 0,9·fu/γM2 appliqué aussi en compression",
    "STATUT": "statut lu sur le seul taux (« attention » dès 85 %)",
    "ARRONDI": "taux écrit à l'entier",
    "ARCS": "arcs en cordes de 15°",
    "ZERO_360": "arc à cheval sur 0°/360° refusé",
    "CERCLE": "tube rond en 24 cordes",
    "COINS": "coins arrondis du tube en 4 cordes chacun",
    "PLEINE_TUBE": "pleine pénétration du tube : une seule ligne moyenne",
    "ESPACEMENT": "espacement des tronçons au-delà de la fig. 4.1 : « dépassé »",
    "DOUBLONS": "doublons non détectés : deux cordons sur la même face comptés deux fois",
    "LIGNE_OBLIQUE": "hors-plan d'un groupe en ligne oblique : M_x·Y/I_x − M_y·X/I_y",
    "CORDONS": "cordons libres : ancienne clé « cordons » (des segments)",
}
NATURES_ATTENDUES = {"STATUT": "affichage", "ARRONDI": "affichage", "CORDONS": "affichage"}   # (décision K2.1 c : ESPACEMENT reste)


def conventions_du_module(m) -> dict:
    """{nom: texte} : chaque constante TEXTE de migration.py écrite en capitales (les conventions de la version 1)."""
    return {k: v for k, v in vars(m).items() if k.isupper() and isinstance(v, str)}


def nature_classee(m) -> list:
    """Les écarts : une convention sans nature, une nature inconnue, un texte qui n'est plus le texte figé."""
    conv = conventions_du_module(m)
    out = [f"{k} sans nature" for k, v in conv.items() if v not in m.NATURE]
    out += [f"nature inconnue : {v!r}" for v in m.NATURE.values() if v not in ("calcul", "affichage")]
    out += [f"{k} : texte changé" for k, v in TEXTES_FIGES.items() if conv.get(k) != v]
    out += [f"{k} : convention inconnue du test" for k in conv if k not in TEXTES_FIGES]
    out += [f"{k} : nature {m.NATURE.get(v)}" for k, v in conv.items()
            if m.NATURE.get(v) != NATURES_ATTENDUES.get(k, "calcul")]
    return out


chk("chaque convention de migration.py a sa nature EXPLICITE (calcul ou affichage) et son texte figé ; STATUT, ARRONDI et "
    "CORDONS sont d'affichage, les autres (ESPACEMENT compris) de calcul", not nature_classee(MG), nature_classee(MG))
chk("de_calcul : la note ne garde que les conventions de calcul, dans leur ordre",
    MG.de_calcul([MG.PLAFOND, MG.STATUT, MG.ARRONDI, MG.ESPACEMENT, MG.CORDONS]) == [MG.PLAFOND, MG.ESPACEMENT])
MG.NOUVELLE = "une convention nouvelle"
chk("mutation : une convention nouvelle sans nature → le contrôle rougit", "NOUVELLE sans nature" in nature_classee(MG))
del MG.NOUVELLE
_nat = dict(MG.NATURE)
MG.NATURE[MG.STATUT] = "calcul"
chk("mutation : STATUT classé « calcul » → le contrôle rougit", any(x.startswith("STATUT : nature") for x in nature_classee(MG)))
MG.NATURE.clear()
MG.NATURE.update(_nat)
_txt = MG.STATUT
MG.STATUT = "statut lu sur le seul taux"
chk("mutation : le texte de STATUT reformulé → le contrôle rougit (une note enregistrée garde l'ancien)",
    "STATUT : texte changé" in nature_classee(MG))
MG.STATUT = _txt

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", str(i)[:600])
sys.exit(1 if KO else 0)
