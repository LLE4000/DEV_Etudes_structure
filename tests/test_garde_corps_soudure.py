# -*- coding: utf-8 -*-
"""Garde-corps, la SOUDURE du montant ou de la console telle que l'écran, la note et les dessins la montrent (relecture du
24/12/2026 des corrections du second audit). Une section par constat : l'état du constat (ANCIEN → NOUVEAU dans l'intitulé), puis la
relation générale balayée. Chaque contrôle rougit quand on retire sa correction (mutations jouées sur une copie). La vérification de
la soudure elle-même : tests/test_audit_soudures_gabarits.py ; la platine et ses ancrages : tests/test_garde_corps_ancrages.py.

    /usr/bin/python3.12 tests/test_garde_corps_soudure.py
"""
import copy
import html
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import note as NT  # noqa: E402
from acier.garde_corps import schemas as SC  # noqa: E402
from api_web import garde_corps as G  # noqa: E402
from api_web import routeur as RO  # noqa: E402
from note_cas_outils import texte_du_cas  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:500]}]" if info and not cond else ""))


def saisir(*pas, etat=None, **sections):
    """Un garde-corps neuf (ou ``etat``) après des saisies faites à l'écran : (« fixation/type », « laterale »)… ; montant=« … »."""
    e = etat or G.nouvel_etat()
    for ch, v in pas:
        m = G.modifier(e, ch.split("/"), v)
        assert m is None, (ch, v, m)
    for role, nom in sections.items():
        G.choisir_section(e, role, nom)
    return e


def soudure(fix, jon, p=None, **sections):
    """Le garde-corps neuf fixé ainsi (« murale » : la main courante au mur), sa soudure : la jonction, et p en pénétration partielle."""
    pas = [("type", "murale")] if fix == "murale" else [("fixation/type", fix)]
    return saisir(*pas, ("fixation/soudure/jonction", jon), *([("fixation/soudure/p", str(p).replace(".", ","))] if p else []), **sections)


def texte(x):
    """Le texte d'un fragment d'écran ou d'un SVG, sans ses balises."""
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", x))).replace("\u202f", " ").replace("\u00a0", " ")


def note(e):
    """Ce que la note PDF du garde-corps écrit, les blancs regroupés."""
    return texte_du_cas(NT.generer_note(e, ET.cas_actif(e), {"nom_projet": "Essai", "partie": "GC", "indice": "A", "date": "24/12/2026"}))


# ======================================================================
print("=== 1. Une pénétration plus grande que la paroi : refusée par son nom, à l'écran et dans la note (majeur : une panne) ===")
MOTIF = "pénétration p = 4 mm plus grande que l'épaisseur t = 3 mm"
for fix, avant in (("laterale", "« IndexError » → "), ("platine", ""), ("soudee", "")):
    e = soudure(fix, "partielle", 4)
    h, n = G.resultat(e, False), note(e)
    rouvert = json.loads(RO.traiter(json.dumps({"module": "garde_corps", "action": "calculer", "etat": e})))
    chk(f"RHS 50x30x3, fixation « {fix} », partielle, p = 4 mm : {avant}refus nommé à l'écran, dans la note et en rouvrant le fichier",
        MOTIF in texte(h["resultat"]) and h["resume"]["statut"] == "Calcul impossible" and MOTIF in n and rouvert.get("ok") and rouvert["resume"]["statut"] == "Calcul impossible",
        (texte(h["resultat"])[:200], h["resume"], MOTIF in n, rouvert.get("erreur")))
# les parois de 2 à 8 mm, creuses et pleines, sous chaque fixation et chaque jonction : jamais une exception, et un refus nommé dès que p > t
PAROIS = {"RHS 50x30x2 (froid)": 2, "RHS 50x30x2.5": 2.5, "RHS 50x30x3": 3, "RHS 60x40x4": 4, "Plat 50x5": 5, "RHS 60x40x6": 6, "Plat 50x8": 8}
faux, n1 = [], 0
for nom, t in PAROIS.items():
    for fix in ("platine", "laterale", "soudee", "murale"):
        for jon, p in (("angle", None), ("partielle", 3), ("partielle", t + 1), ("pleine", None)):
            e = soudure(fix, jon, p, **{"console" if fix == "murale" else "montant": nom})
            try:
                h = G.resultat(e, False)
            except Exception as err:  # noqa: BLE001
                faux.append((nom, fix, jon, p, repr(err)[:80]))
                continue
            n1 += 1
            motif = f"pénétration p = {ET.AF.saisie(p or 0)} mm plus grande que l'épaisseur t = {ET.AF.saisie(t)} mm"
            if (motif in texte(h["resultat"])) != (jon == "partielle" and p > t) or (jon == "partielle" and p > t and h["resume"]["statut"] != "Calcul impossible"):
                faux.append((nom, fix, jon, p, h["resume"]["statut"], texte(h["resultat"])[:120]))
chk(f"{n1} états (quatre fixations, trois jonctions, parois de 2 à 8 mm) à l'écran : jamais une exception ; p > t refusé par son nom, p ≤ t jamais", n1 == 112 and not faux, faux[:3])

# ======================================================================
print("\n=== 2. Un seul mot pour un état : la pastille de la note, son résumé, le verdict du garde-corps ouvert ===")


def mots(e):
    """(le mot de la pastille de la note, celui de son résumé, la couleur et le mot du VERDICT du garde-corps ouvert).
    (25/12/2026 — la suite SUIT : le verdict est un MOT à côté du nom, ``vd`` ; la grande pastille du taux n'existe plus.)"""
    h = G.resultat(e, False)
    v = re.search(r'<span class="vd (\w+)"[^>]*>.*?</i>([^<]+)</span>', h["resultat"], re.S)
    return texte(h["statut_html"]).strip(), h["resume"]["statut"], (v[1], v[2])


CHARGE = [("charges/Q", "0,5"), ("methode/comb", "max")]                 # la charge en tête posée : « à vérifier » ne vient plus que de la soudure
COURT = [("geometrie/troncons/0/L", "2100"), ("geometrie/troncons/0/s_max", "500"), ("methode/mode", "eurocode"), ("fixation/type", "soudee")]
mince = saisir(*COURT, *CHARGE, ("geometrie/H", "900"), montant="RHS 50x30x2 (froid)")
deux = saisir(*CHARGE)
deux["cas"].append(copy.deepcopy(mince["cas"][0]))
m2 = mots(deux)
chk("deux garde-corps, le second à paroi de 2 mm : pastille « Conforme », résumé « À vérifier » → « À vérifier » pour les deux",
    m2[:2] == ("À vérifier", "À vérifier") and G.resultat(saisir(*CHARGE), False)["resume"]["statut"] == "Conforme", m2)
chk("… et ce garde-corps ouvert : son verdict est ce mot, à sa couleur — « À vérifier » (67 %), jamais « Conforme »", mots(mince)[1:] == ("À vérifier", ("v", "À vérifier")), mots(mince))
for nom, charge in (("la charge en tête posée", CHARGE), ("la charge en tête non prise", [])):
    e = saisir(*COURT, *charge, montant="Plat 80x20")
    e["cas"][0]["fixation"]["soudure"]["troncons"] = {"n": 1, "l": 60.0}
    r = ET.verifier(e["cas"][0])
    e2 = copy.deepcopy(e)
    e2["cas"].append(copy.deepcopy(saisir(*CHARGE)["cas"][0]))
    a, b = mots(e), mots(e2)
    chk(f"une règle de la soudure violée à faible taux (un seul tronçon centré, {nom}) : « Non conforme » partout, jamais « À vérifier »",
        r["statut"] == ET.NOK and r["taux_max"] < 1 and a[1] == "Non conforme" and a[2] == ("r", "Non conforme") and b[:2] == ("Non conforme", "Non conforme"), (r["statut"], a, b))
RANG = "pfvr"
# (réunion du 24/12/2026, le contrôle SUIT : la règle, ``_pas_mieux``, est devenue celle de toutes les notes, ``commun.pire_niveau`` ; ``_niveau_cas`` la lit)


def niveau_de(t, s, av=()):
    return G._niveau_cas({"statut": s, "taux_max": t, "gouvernant": "M1", "a_verifier": list(av)})


chk("quel que soit le taux, le niveau n'est jamais meilleur que l'état du moteur, ni « non conforme » ramené à « à vérifier »",
    all(RANG.index(niveau_de(t, s, av)) >= max(RANG.index(G.C.niveau(t)), RANG.index({ET.ATTENTION: "f", ET.NOK: "r"}.get(s, "p")), 2 if av else 0)
        for t in (0.5, 0.97, 1.2) for s in (ET.OK, ET.ATTENTION, ET.NOK) for av in ((), ("la charge en tête",)))
    and niveau_de(0.5, ET.REFUS) == "x")

# ======================================================================
print("\n=== 3. « Le plus léger qui tient » ne propose que ce que la soudure accepte ===")
# EN 1993-1-8 §4.1(1) : 2,5 mm au moins pour une section creuse, 4 mm pour une pièce pleine ; et p ≤ t en pénétration partielle
faux, n3, vus = [], 0, set()
for fix in ("platine", "laterale", "soudee", "murale"):
    role = "console" if fix == "murale" else "montant"
    for jon, p in (("angle", None), ("partielle", 3), ("partielle", 5), ("pleine", None)):
        # la section posée laisse la fixation se calculer ; l'étoile est lue, posée, puis vérifiée
        e = saisir(*CHARGE, etat=soudure(fix, jon, p, **{role: "RHS 60x40x6"}))
        o = G._optimaux(e["cas"][0]).get(role)
        if not o:
            continue
        n3 += 1
        G.choisir_section(e, role, o["nom"])
        r = ET.verifier(e["cas"][0])
        sec = ET.BI.section({"nom": o["nom"]})
        t = ET.BI.epaisseur(sec)[0]
        vus.add((o["nom"], t))
        hors = [m for m in r["messages"] if "§4.1(1)" in m or (m.startswith("Refus") and "pénétration" in m)]
        if hors or t < (2.5 if ET.BI.est_creux(sec) else 4.0) or (jon == "partielle" and t < p):
            faux.append((fix, jon, p, o["nom"], r["statut"], hors[:1]))
chk(f"{n3} étoiles (quatre fixations, trois jonctions, p de 3 et 5 mm), posées puis vérifiées : jamais « pièces minces », jamais un refus de la pénétration "
    "(avant : RHS 50×30×2 proposé sous p = 3 mm, aussitôt refusé)", n3 == 16 and not faux, (n3, faux[:3], sorted(vus)))
neuf = saisir()
c3 = ET.candidats(neuf["cas"][0], "montant", ["creux", "froid"], 8.0)
leger = min((c for c in c3 if c["taux"] <= 1), key=lambda c: c["masse"])
chk("le garde-corps neuf : la section la plus légère tient (RHS 50×30×2) mais n'est pas soudable ; l'étoile et le tableau du sélecteur proposent la première qui l'est",
    leger["section"]["t"] < 2.5 and not leger["soudable"] and ET.plus_leger(c3)["section"]["t"] >= 2.5
    and ET.plus_leger(c3)["masse"] == min(c["masse"] for c in c3 if c["taux"] <= 1 and c["section"]["t"] >= 2.5), (leger["section"]["nom"], ET.plus_leger(c3)["section"]["nom"]))
scelle = saisir(("fixation/type", "scellee"))
chk("sans soudure (montant scellé), et pour la main courante, rien n'est écarté", all(c["soudable"] for c in ET.candidats(scelle["cas"][0], "montant", ["creux", "froid"], 8.0))
    and all(c["soudable"] for c in ET.candidats(neuf["cas"][0], "lisse", ["creux", "froid"], 8.0)))
for nom in ("RHS 50x30x3 (froid)", "RHS 50x30x2 (froid)"):
    e = saisir(montant=nom)
    t3 = note(e)
    # (01/01/2027 — la suite SUIT la note A3 : la table des sections essayées est devenue une phrase, la plus légère qui tient)
    propose = re.search(r"la section la plus légère qui tient, comme montant principal : (.+?) \([\d,]+ kg/m, [\d,]+ %\)", t3)
    minces = {ET.ecrite(c["section"]["nom"]) for c in ET.candidats(e["cas"][0], "montant", ["froid"], 15.0) if not c["soudable"]}
    dites = {x for x in minces if x in t3}
    chk(f"la note d'un {nom} ne nomme, hors la section retenue, et ne propose que ce que la soudure accepte (avant : RHS 50×30×2 (froid), 91 %)",
        propose and propose[1] == "RHS 50×25×2,5 (froid)" and len(minces) == 5 and dites == minces & {ET.ecrite(nom)}, (propose and propose[1], minces, dites))

# ======================================================================
print("\n=== 4. Les dessins montrent la soudure CHOISIE ===")


def dessins(e):
    """{vue: (les étiquettes « a … » et « s … », le nombre de triangles d'un cordon d'angle)} de la platine et du pied."""
    out = {}
    for cle, _titre, d in SC.vues(ET.verifier(e["cas"][0])):
        if cle in ("platine", "pied", "coupe"):
            t = texte(SC.svg(d, "essai"))
            out[cle] = (sorted(set(re.findall(r"(?<![\w_=])([as] ?\d+(?:,\d+)?)(?![\w,])", t))), sum(1 for p in d.corps if "wb" in (p.get("cls") or []) and len(p.get("pts") or []) == 3))
    return out


def attendu(jon, cle, fix):
    return {"angle": ["a 4"], "partielle": ["s 3"], "pleine": []}[jon] if cle == "pied" or (cle == "platine" and fix == "laterale") else []


faux = []
for fix in ("laterale", "platine", "soudee", "murale"):
    for nom in ("RHS 50x30x3", "Plat 50x10"):
        for jon in ("angle", "partielle", "pleine"):
            d = dessins(soudure(fix, jon, 3 if jon == "partielle" else None, **{"console" if fix == "murale" else "montant": nom}))
            for cle, (etiq, tri) in d.items():
                if etiq != attendu(jon, cle, fix) or (jon != "angle" and tri) or (jon == "angle" and cle == "pied" and tri != 2):
                    faux.append((fix, nom, jon, cle, etiq, tri))
chk("latérale : « a 4 » et deux cordons d'angle quelle que soit la soudure → « a 4 », « s 3 » ou rien, des triangles pour le seul cordon d'angle ; de même au pied, sur un "
    "plat et au mur, tube ou plat (24 états)", not faux, faux[:4])
renfort = saisir(("fixation/soudure/renfort", "3"), etat=soudure("laterale", "partielle", 3))
chk("une pénétration partielle et son renfort (p = 3, a_r = 3) : « s 6 », et les deux triangles du seul renfort", dessins(renfort)["pied"] == (["s 6"], 2), dessins(renfort))

# ======================================================================
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, info in KO:
    print("ECHEC :", n, info)
sys.exit(1 if KO else 0)
