# -*- coding: utf-8 -*-
"""La GARDE de la parité gelée (``tests/parite_gelee/``) : ce qui remplace, depuis le retrait de l'application Streamlit
(27/12/2026, migration vers le seul site, étape 3), la comparaison en direct du site à ses écrans d'origine.

Un gel ne se refait pas — sa référence, l'écran, n'existe plus. Cette suite tient donc ce qu'aucune autre ne peut tenir :

  1. L'OUTIL prend l'empreinte qu'il dit : au BIT près pour un flottant (1 ≠ 1.0, −0.0 ≠ 0.0, numpy compris), sans
     dépendre de l'ordre des clés ni de celui d'un ensemble ; il REFUSE ce qui ne se fige pas (octets, date, objet).
  2. UN GEL se comporte comme sa suite le croit (joué dans un dossier temporaire) : le fichier absent arrête, un gel
     existant ne se refait pas, un bit changé rougit, une clé du gel laissée de côté rougit, une clé jouée deux fois
     arrête, ``egal`` ne note rien, le minimum de ``conclure`` rougit, rien n'est écrit hors de « geler » et « regeler » ;
     un regel demande sa raison, ne touche que ce qui diffère, et écrit de quoi se défaire.
  3. LES FICHIERS du dossier : chaque gel et chaque relevé est connu d'ici, bien formé, daté, au commit du retrait — et
     porte son SCEAU du premier jour. Un gel refait (« rm » puis « geler »), une empreinte ou un relevé retouchés à la
     main rougissent ici ; seul un regel motivé, écrit dans le fichier, passe (ses révisions se défont jusqu'au sceau).
     Un relevé dont le CODE qu'il tenait est retiré part avec lui : il reste inscrit ici (``RELEVES_RETIRES`` : son sceau,
     le jour, la raison) et son fichier n'est plus au dossier — il se retrouve dans l'historique, sous ce sceau.
  4. LES SUITES : chaque gel est ouvert par UNE suite, qui le conclut (``conclure``) ; chaque relevé est lu par une suite.
  5. LA MESURE datée du retrait (``docs/site/mesures/2026-12-27_retrait_streamlit.md``) nomme chaque gel avec son nombre
     d'empreintes, et chaque relevé.

    python3 tests/test_parite_gelee.py
"""
import datetime
import json
import math
import os
import re
import shutil
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
import parite_gelee as PG  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


# LES SCEAUX DU PREMIER JOUR. Un gel : (nombre d'empreintes, empreinte de ses empreintes) le jour où il a été pris, sur le
# code du commit a5c3cf62 ; un relevé : l'empreinte de son contenu. Ces deux tables ne changent pas : un calcul qui change
# se porte par un regel motivé (GEL_PARITE=regeler GEL_RAISON=…), que le fichier écrit et que le contrôle 3 sait défaire.
GELS = {
    "api_web_assemblages": (537, "e81bf2f6d4c6c1a7"),
    "api_web_assemblages_pied": (283, "800ff813a8ce9e7d"),
    "api_web_assemblages_poteau": (867, "1ac88040ed799258"),
    "api_web_soudures": (305, "5e2b08e0d66df090"),
    "catalogue_moteur": (254, "402d59c0cb4a134e"),
    "charges_plancher_parite": (793, "ee3a2b0f98f9993c"),
    "dalle_moteur": (98, "92607855dcd0d853"),
    "enrobage_moteur": (89, "6cc97cc1bdf1fb7b"),
    "flambement_moteur": (1, "e83523341bf0b527"),
    "maturite_moteur": (56, "eb962bf9287fd58f"),
    "note_a3": (2, "65495438b3b609eb"),
    "note_assemblages": (51, "8f8ec2477096030c"),
    "poutre_moteur": (163, "6649ce14c99589f1"),
    "predalle_moteur": (95, "7ab061b410cf577c"),
    "sol_moteur": (139, "b67fe354c2251de9"),
}
RELEVES = {
    "catalogue_etats": "9ff83d657d77e8f9",
    "enrobage_ecran": "902e5f8e92c8d1ba",
    "flambement_chi_ecran": "1dceb85a4123ac0e",
    "plancher_ecran": "e38f5d33daba81f7",
    "soudures_saisies": "d020ff0d7440a68e",
}
# LES RELEVÉS RETIRÉS : (sceau du premier jour, jour du retrait, raison). Un relevé ne tient plus rien quand le code qu'il
# tenait est retiré ; il ne s'efface pas en silence pour autant — son sceau reste ici, et le fichier se retrouve dans
# l'historique (au commit c381c494, sous ce sceau).
RELEVES_RETIRES = {
    "sol_fichiers": ("2269f6868a9d62c2", "28/12/2026",
                     "Migration, étape 4 (4-A2) : le site n'ouvre plus les fichiers de l'ancienne application, décision du propriétaire. "
                     "Ce relevé tenait la lecture d'un fichier raideur_sol.json (sol/rigidite.depuis_payload), retirée avec son champ."),
}
MESURE = os.path.join(RACINE, "docs", "site", "mesures", "2026-12-27_retrait_streamlit.md")
RETRAIT = datetime.date(2026, 12, 27)


def jour(texte):
    """Une date « jj/mm/aaaa » (None si ce n'en est pas une)."""
    try:
        return datetime.datetime.strptime(texte, "%d/%m/%Y").date()
    except (TypeError, ValueError):
        return None


def leve(erreur, f, *a):
    """``f(*a)`` lève-t-elle ``erreur`` ? Rend son message (ou None)."""
    try:
        f(*a)
    except erreur as ex:
        return str(ex) or type(ex).__name__
    return None


# =================================================================== 1. l'outil : l'empreinte dit ce qu'elle doit dire
print("=== 1. L'empreinte : au bit près, sans dépendre de l'ordre, et rien d'autre que des valeurs")
e = PG.empreinte
chk("une empreinte : 16 caractères hexadécimaux, la même à chaque fois", re.fullmatch(r"[0-9a-f]{16}", e({"a": 1.5})) and e({"a": 1.5}) == e({"a": 1.5}))
chk("au BIT près : 0,1 + 0,2 n'a pas l'empreinte de 0,3 ; le flottant voisin (nextafter) non plus",
    e(0.1 + 0.2) != e(0.3) and e(1.0) != e(math.nextafter(1.0, 2.0)))
chk("un entier n'est pas un flottant (1 ≠ 1.0), −0.0 n'est pas 0.0, vrai n'est pas 1",
    len({e(1), e(1.0), e(True)}) == 3 and e(-0.0) != e(0.0))
chk("les non finis se figent, chacun à part (nan, +inf, −inf)", len({e(float("nan")), e(float("inf")), e(float("-inf"))}) == 3)
chk("l'ordre des clés ne compte pas ; une clé entière s'écrit comme son texte ; un tuple vaut sa liste",
    e({"a": 1, "b": [1, 2]}) == e({"b": (1, 2), "a": 1}) and e({1: "x"}) == e({"1": "x"}))
chk("un ensemble se fige trié : son ordre de parcours ne compte pas", e({3, 1, 2}) == e({2, 3, 1}) == e(frozenset((1, 2, 3))) and e({1, 2}) != e({1, 3}))
chk("l'ordre d'une LISTE compte", e([1, 2]) != e([2, 1]))
import numpy as np  # noqa: E402
chk("un nombre numpy vaut le nombre Python de même valeur (float64 → flottant, int64 → entier)",
    e(np.float64(0.1)) == e(0.1) and e(np.int64(7)) == e(7) and e({"v": np.float64(2.5)}) == e({"v": 2.5}))
refus = {nom: leve(TypeError, e, x) for nom, x in (("octets", b"a"), ("date", datetime.date(2026, 12, 27)), ("objet", object()),
                                                    ("complexe", 1j), ("tableau numpy", np.zeros(2)))}
chk("ce qui ne se fige pas est REFUSÉ (TypeError) : des octets, une date, un objet, un complexe, un tableau numpy",
    all(refus.values()), refus)
chk("deux clés qui s'écrivent pareil (1 et « 1 ») : refusé, pas fusionné", leve(TypeError, e, {1: "a", "1": "b"}))

# =================================================================== 2. un gel, joué dans un dossier temporaire
print("\n=== 2. Un gel : ce que sa suite peut en attendre")
VRAI_DOSSIER, TMP = PG.DOSSIER, tempfile.mkdtemp(prefix="gel_")
ENV0 = {k: os.environ.get(k) for k in ("GEL_PARITE", "GEL_RAISON", "GEL_VOIR")}


def env(mode="", raison=None):
    for k, v in (("GEL_PARITE", mode), ("GEL_RAISON", raison), ("GEL_VOIR", None)):
        if v:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)


def jouer(objets, mode="", raison=None, nom="essai"):
    """Un passage d'une suite : ouvre le gel ``nom``, tient chaque objet, rend (le gel, les réponses de ``tenir``)."""
    env(mode, raison)
    g = PG.Gel(nom)
    return g, {k: g.tenir(k, v) for k, v in objets.items()}


def lu(nom="essai"):
    with open(os.path.join(TMP, nom + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


def octets(nom="essai"):
    with open(os.path.join(TMP, nom + ".json"), "rb") as fh:
        return fh.read()


CAS = {"a · résultat": {"taux": 0.87, "ok": True}, "b · liste": [1, 2.5, "x"], "c · texte": "c_nom = 35 mm"}
PG.DOSSIER = TMP
try:
    env()
    chk("sans fichier, hors « geler » : la suite S'ARRÊTE (FileNotFoundError « le gel de la suite manque ») — elle ne passe pas à vide",
        "le gel de la suite manque" in (leve(FileNotFoundError, PG.Gel, "essai") or ""))
    env("fondre")
    chk("un GEL_PARITE inconnu arrête (ValueError)", leve(ValueError, PG.Gel, "essai"))
    g, rep = jouer(CAS, "geler")
    n, ecarts, manquantes = g.bilan()
    f = lu()
    chk("« geler » écrit le fichier : suite, commit du retrait, date du jour, ce que c'est, les empreintes triées, aucune révision",
        list(f) == ["suite", "commit", "quand", "quoi", "cas", "revisions"] and f["suite"] == "essai" and f["commit"] == PG.COMMIT == "a5c3cf62"
        and jour(f["quand"]) == datetime.date.today() and f["revisions"] == [] and list(f["cas"]) == sorted(CAS)
        and f["cas"] == {k: e(v) for k, v in CAS.items()} and (n, ecarts, manquantes) == (3, [], []) and all(rep.values()), f)
    env("geler")
    chk("un gel qui existe ne se REFAIT pas : « geler » arrête (ValueError)", "ne se refait pas" in (leve(ValueError, PG.Gel, "essai") or ""))
    premier = octets()
    g, rep = jouer(CAS)
    chk("les mêmes objets : chaque « tenir » répond vrai, le bilan est (3 jouées, aucun écart, aucune oubliée)",
        all(rep.values()) and g.bilan() == (3, [], []))
    g, rep = jouer({**CAS, "a · résultat": {"taux": math.nextafter(0.87, 1.0), "ok": True}})
    vus = []
    PG.conclure(lambda nom, cond, info="": vus.append((nom, cond, info)), g, 3)
    chk("UN BIT changé dans un résultat : « tenir » répond faux pour cette clé seule, et « conclure » rougit en la nommant",
        rep == {"a · résultat": False, "b · liste": True, "c · texte": True} and len(vus) == 1 and vus[0][1] is False
        and "a · résultat" in vus[0][2], (rep, vus))
    g, rep = jouer({k: v for k, v in CAS.items() if k != "b · liste"})
    vus = []
    PG.conclure(lambda nom, cond, info="": vus.append((nom, cond, info)), g, 2)
    chk("une clé du gel que la suite ne rejoue PLUS : « conclure » rougit en la nommant (un cas retiré ne passe pas en silence)",
        all(rep.values()) and g.bilan() == (2, [], ["b · liste"]) and vus[0][1] is False and "b · liste" in vus[0][2], (rep, vus))
    g, rep = jouer({**CAS, "d · neuf": 1})
    chk("une clé que le gel ne connaît pas : écart (elle n'a pas été gelée avec l'écran)", rep["d · neuf"] is False and g.bilan()[1] == ["d · neuf"])
    g, rep = jouer(CAS)
    chk("une clé jouée deux fois arrête (ValueError) : deux objets ne se cachent pas sous un nom", "deux fois" in (leve(ValueError, g.tenir, "c · texte", "x") or ""))
    g, rep = jouer({"a · résultat": CAS["a · résultat"]})
    chk("« egal » compare sans noter : vrai sur l'objet gelé, faux sur un autre, et le bilan n'a pas bougé",
        g.egal("b · liste", CAS["b · liste"]) and not g.egal("b · liste", [1, 2.5, "y"]) and not g.egal("inconnue", 1)
        and g.bilan() == (1, [], ["b · liste", "c · texte"]))
    g, rep = jouer(CAS)
    vus = []
    PG.conclure(lambda nom, cond, info="": vus.append((nom, cond)), g, 4)
    g, rep = jouer(CAS)
    PG.conclure(lambda nom, cond, info="": vus.append((nom, cond)), g, 3)
    chk("« conclure » : rouge sous le minimum annoncé (3 jouées pour 4), vert à 3 ; son nom dit la suite, le nombre et le commit",
        [c for _, c in vus] == [False, True] and vus[1][0].startswith("parité gelée (essai) : 3 empreintes") and "a5c3cf62" in vus[1][0], vus)
    chk("hors « geler » et « regeler », RIEN n'est écrit : le fichier est resté le même, octet pour octet", octets() == premier)
    env("regeler")
    chk("« regeler » sans raison arrête (ValueError) : un calcul qui change se dit", "GEL_RAISON" in (leve(ValueError, PG.Gel, "essai") or ""))
    g, rep = jouer(CAS, "regeler", "essai : rien n'a changé")
    g.bilan()
    chk("un regel où rien ne diffère n'écrit rien (aucune révision vide)", octets() == premier)
    # un regel motivé : une empreinte change, une clé part, une clé arrive
    apres = {"a · résultat": {"taux": 0.9, "ok": True}, "c · texte": CAS["c · texte"], "d · neuf": [3]}
    g, rep = jouer(apres, "regeler", "essai : le taux passe à 0,9")
    g.bilan()
    f = lu()
    rev = f["revisions"][-1] if f["revisions"] else {}
    chk("un regel motivé : les empreintes sont celles du jour ; la révision écrit la date, la raison, les clés touchées (changée, neuve, "
        "retirée) et l'empreinte que chacune avait AVANT (aucune pour la neuve) — la clé intacte n'y est pas",
        f["cas"] == {k: e(v) for k, v in apres.items()} and len(f["revisions"]) == 1 and jour(rev.get("quand")) == datetime.date.today()
        and rev.get("raison") == "essai : le taux passe à 0,9" and rev.get("cles") == ["a · résultat", "d · neuf", "(retirée) b · liste"]
        and rev.get("avant") == {"a · résultat": e(CAS["a · résultat"]), "d · neuf": None, "b · liste": e(CAS["b · liste"])}, f)
    apres2 = {**apres, "a · résultat": {"taux": 0.95, "ok": False}, "b · liste": [9]}
    g, rep = jouer(apres2, "regeler", "essai : seconde révision")
    g.bilan()
    f = lu()
    chk("les révisions se DÉFONT, de la dernière à la première, jusqu'aux empreintes du premier jour (deux regels : changée deux fois, "
        "retirée puis revenue, neuve)", len(f["revisions"]) == 2 and PG.origine(f) == {k: e(v) for k, v in CAS.items()}
        and PG.empreinte(PG.origine(f)) == PG.empreinte(json.loads(premier)["cas"]), PG.origine(f))
    g, rep = jouer(apres2)
    chk("après le regel, la suite est verte sur le calcul du jour", all(rep.values()) and g.bilan() == (4, [], []))
finally:
    PG.DOSSIER = VRAI_DOSSIER
    for k, v in ENV0.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    shutil.rmtree(TMP, ignore_errors=True)

# =================================================================== 3. les fichiers du dossier : connus, bien formés, scellés
print("\n=== 3. Les fichiers de tests/parite_gelee/ : connus d'ici, bien formés, sous leur sceau du premier jour")
presents = sorted(n for n in os.listdir(PG.DOSSIER) if n != "__pycache__")
attendus = sorted(["__init__.py"] + [n + ".json" for n in list(GELS) + list(RELEVES)])
chk(f"le dossier porte l'outil, les {len(GELS)} gels et les {len(RELEVES)} relevés connus d'ici — aucun fichier de plus, aucun de moins",
    presents == attendus, sorted(set(presents) ^ set(attendus)))
FICHIERS = {}
for nom in list(GELS) + list(RELEVES):
    chemin = os.path.join(PG.DOSSIER, nom + ".json")
    if os.path.isfile(chemin):
        with open(chemin, encoding="utf-8") as fh:
            FICHIERS[nom] = json.load(fh)
mal, refaits = {}, {}
for nom, (nombre, sceau) in GELS.items():
    f = FICHIERS.get(nom)
    if f is None:
        mal[nom] = "absent"
        continue
    defauts = []
    if list(f) != ["suite", "commit", "quand", "quoi", "cas", "revisions"]:
        defauts.append(f"clés {list(f)}")
    elif f["suite"] != nom or f["commit"] != PG.COMMIT or not (jour(f["quand"]) and jour(f["quand"]) >= RETRAIT) or not f["quoi"].strip():
        defauts.append("en-tête (suite, commit, date, quoi)")
    elif not f["cas"] or list(f["cas"]) != sorted(f["cas"]) or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{16}", v) for v in f["cas"].values()):
        defauts.append("empreintes (vides, non triées ou mal formées)")
    else:
        for r in f["revisions"]:
            touchees = [c[len("(retirée) "):] if c.startswith("(retirée) ") else c for c in r.get("cles") or []]
            if not (jour(r.get("quand")) and jour(r["quand"]) >= jour(f["quand"]) and len((r.get("raison") or "").strip()) >= 12
                    and touchees and sorted(touchees) == sorted(r.get("avant") or {})):
                defauts.append(f"révision mal écrite : {str(r)[:120]}")
    if defauts:
        mal[nom] = defauts
        continue
    d_origine = PG.origine(f)
    if (len(d_origine), PG.empreinte(d_origine)) != (nombre, sceau):
        refaits[nom] = (len(d_origine), PG.empreinte(d_origine))
chk(f"chaque gel est bien formé : ses six clés, son nom, le commit {PG.COMMIT}, une date ≥ 27/12/2026, des empreintes triées de 16 "
    "caractères, des révisions datées, motivées et réversibles", not mal, mal)
chk(f"AUCUN gel n'a été refait ni retouché : révisions défaites, chacun retrouve son nombre d'empreintes et son sceau du premier jour "
    f"({sum(n for n, _ in GELS.values())} empreintes en {len(GELS)} gels)", not mal and not refaits, refaits)
mal, retouches = {}, {}
for nom, sceau in RELEVES.items():
    f = FICHIERS.get(nom)
    if f is None:
        mal[nom] = "absent"
    elif list(f)[:3] != ["quoi", "commit", "releve"] or len(f["quoi"].strip()) < 60 or f["commit"] != PG.COMMIT \
            or not (jour(f["releve"]) and jour(f["releve"]) >= RETRAIT) or len(f) < 4:
        mal[nom] = list(f)[:4]
    elif PG.empreinte(f) != sceau:
        retouches[nom] = PG.empreinte(f)
chk(f"chaque relevé dit d'abord QUOI (une phrase), à quel commit ({PG.COMMIT}) et quel jour il a été pris sur l'écran, puis porte ses données",
    not mal, mal)
chk("AUCUN relevé n'a été retouché : chacun a son sceau du jour du relevé (son écran n'existe plus pour le refaire)", not mal and not retouches, retouches)
retires_mal = {nom: (sceau, quand, raison[:40]) for nom, (sceau, quand, raison) in RELEVES_RETIRES.items()
               if not (re.fullmatch(r"[0-9a-f]{16}", sceau) and jour(quand) and jour(quand) >= RETRAIT and len(raison.strip()) >= 60)
               or nom in RELEVES or nom in GELS or os.path.exists(os.path.join(PG.DOSSIER, nom + ".json"))}
chk(f"un relevé RETIRÉ reste inscrit — son sceau du premier jour, le jour, la raison — et son fichier n'est plus au dossier "
    f"({len(RELEVES_RETIRES)} : {', '.join(RELEVES_RETIRES)})", bool(RELEVES_RETIRES) and not retires_mal, retires_mal)
sceaux = [s for _, s in GELS.values()] + list(RELEVES.values()) + [s for s, _, _ in RELEVES_RETIRES.values()]
chk("les sceaux sont tous différents (deux fichiers ne se couvrent pas l'un l'autre)", len(set(sceaux)) == len(sceaux))

# le contrôle sait rougir : une empreinte retouchée à la main, sans révision, casse le sceau ; écrite en révision, elle passe
f = json.loads(json.dumps(FICHIERS.get("note_a3") or {"cas": {"x": "0" * 16}, "revisions": []}))
cle = sorted(f["cas"])[0]
ancienne, f["cas"][cle] = f["cas"][cle], "0123456789abcdef"
casse = PG.empreinte(PG.origine(f))
f["revisions"] = f["revisions"] + [{"quand": "28/12/2026", "raison": "essai de la garde", "cles": [cle], "avant": {cle: ancienne}}]
chk("le sceau sait rougir : une empreinte retouchée À LA MAIN change le sceau ; la même, portée par une révision écrite, le retrouve",
    "note_a3" in FICHIERS and casse != GELS["note_a3"][1] and PG.empreinte(PG.origine(f)) == GELS["note_a3"][1], (casse, cle))

# =================================================================== 4. les suites : un gel, une suite qui le conclut
print("\n=== 4. Les suites : chaque gel est ouvert par une suite qui le conclut ; chaque relevé est lu")
SUITES = {}
for n in sorted(os.listdir(os.path.join(RACINE, "tests"))):
    if n.startswith("test_") and n.endswith(".py") and n != os.path.basename(__file__):
        with open(os.path.join(RACINE, "tests", n), encoding="utf-8") as fh:
            SUITES[n] = fh.read()
ouvertures = {}
for n, texte in SUITES.items():
    for nom in re.findall(r'\bGel\("([^"]+)"\)', texte):
        ouvertures.setdefault(nom, []).append(n)
chk("chaque gel est ouvert (Gel(\"…\")) par UNE suite et une seule ; aucune suite n'ouvre un gel inconnu d'ici",
    sorted(ouvertures) == sorted(GELS) and all(len(v) == 1 for v in ouvertures.values()),
    {k: v for k, v in ouvertures.items() if len(v) != 1 or k not in GELS} or sorted(set(GELS) - set(ouvertures)))
sans_fin = {}
for nom, suites in ouvertures.items():
    for n in suites:
        fins = re.findall(r"^[ \t]*conclure\(chk, GEL, (\d+)\)", SUITES[n], re.M)
        if len(fins) != 1 or SUITES[n].count('Gel("') != 1 or not 1 <= int(fins[0]) <= len((FICHIERS.get(nom) or {}).get("cas", ())):
            sans_fin[n] = fins
chk("chaque suite qui ouvre un gel le CONCLUT une fois (conclure(chk, GEL, minimum)) — sans quoi une clé oubliée ne rougirait pas — avec "
    "un minimum que son gel atteint", not sans_fin, sans_fin)
non_lus = [nom for nom in RELEVES if not any(f"{nom}.json" in t for t in SUITES.values())]
chk("chaque relevé est lu par une suite au moins (son nom de fichier y est)", not non_lus, non_lus)

# =================================================================== 5. la mesure datée du retrait
print("\n=== 5. La mesure datée du retrait nomme chaque gel, avec son nombre d'empreintes, et chaque relevé")
mesure = ""
if os.path.isfile(MESURE):
    with open(MESURE, encoding="utf-8") as fh:
        mesure = fh.read()
lignes = mesure.split("\n")
absents = [nom for nom, (nombre, _) in GELS.items()
           if not any(f"`{nom}.json`" in li and re.search(rf"\|\s*{nombre}\s*\|", li) for li in lignes)]
absents += [nom for nom in list(RELEVES) + list(RELEVES_RETIRES) if f"`{nom}.json`" not in mesure]   # (une mesure datée ne se réécrit pas)
chk("docs/site/mesures/2026-12-27_retrait_streamlit.md existe, cite le commit du retrait, et nomme chaque gel sur une ligne qui porte son "
    "nombre d'empreintes du premier jour, et chaque relevé", bool(mesure) and PG.COMMIT in mesure and not absents, absents or "mesure absente")

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:240])
sys.exit(1 if KO else 0)
