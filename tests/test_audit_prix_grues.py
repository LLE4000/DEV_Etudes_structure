# -*- coding: utf-8 -*-
"""Prix des grues — les corrections de l'AUDIT du 28/11/2026 (docs/site/PRIX_GRUES.md § 8), une section par identifiant,
sur la base de test (tests/donnees/prix_grues_base_test.json : prix FICTIFS, loueurs A/B/C).

Chaque contrôle écrit dans son intitulé l'ANCIEN résultat (le code d'avant la correction) et le NOUVEAU, sur un cas
chiffré. Chaque correction a sa MUTATION (la correction retirée sur une copie du code) : la section qui la garde doit
rougir — c'est la preuve qu'elle est mesurée. Joué sur le code d'avant les corrections, ce fichier rougit 57 fois sur 66
(les 9 autres contrôles disent ce qui ne devait PAS changer).

    /usr/bin/python3.12 tests/test_audit_prix_grues.py                     # tout, mutations comprises
    /usr/bin/python3.12 tests/test_audit_prix_grues.py --rapide [--section PG-02] [--racine dossier]
"""
import base64
import datetime as dt
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
ARGS = sys.argv[1:]
RACINE_MOTEUR = ARGS[ARGS.index("--racine") + 1] if "--racine" in ARGS else RACINE
SECTION = ARGS[ARGS.index("--section") + 1] if "--section" in ARGS else None
RAPIDE = "--rapide" in ARGS
os.chdir(RACINE)
sys.path.insert(0, RACINE_MOTEUR)

import openpyxl  # noqa: E402

from api_web import prix_grues as PG  # noqa: E402
from api_web import prix_grues_commun as PC  # noqa: E402
from api_web import prix_grues_rapport as RP  # noqa: E402
from api_web import prix_grues_textes as TX  # noqa: E402
from api_web import routeur  # noqa: E402
from grues.prix import base as B  # noqa: E402
from grues.prix import calcul as K  # noqa: E402
from grues.prix import dossiers as D  # noqa: E402
from grues.prix import ecussons as E  # noqa: E402
from grues.prix import edition as ED  # noqa: E402
from grues.prix import fichier_loueur as FL  # noqa: E402
from grues.prix import fondations as F  # noqa: E402
from grues.prix import import_loueur as IL  # noqa: E402
from grues.prix import lecture_loueur as LL  # noqa: E402
from grues.prix import periode as P  # noqa: E402
from grues.prix import xlsx as X  # noqa: E402

AUJ = dt.date(2026, 11, 14)
PG.AUJOURDHUI = AUJ
BASE_TEST = os.path.join(ICI, "donnees", "prix_grues_base_test.json")
REMPLI = os.path.join(ICI, "donnees", "prix_grues_loueur_a_rempli.xlsx")
TEXTE_BASE = open(BASE_TEST, encoding="utf-8").read()
OK, KO = [], []
NBSP, FINE = " ", " "


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info != "" and not cond else ""))


def charger():
    return json.loads(TEXTE_BASE)


def plat(s: str) -> str:
    """Un texte de l'écran ou d'un PDF, ses espaces (fines, insécables) ramenées à l'espace simple."""
    return re.sub(r"[   ]+", " ", s or "")


class Ecran:
    """Une note du module et son carnet, comme le navigateur les tient (le routeur, en JSON)."""

    def __init__(self, texte_base=None):
        self.etat, self.carnet, self.r = None, [], None
        self.envoyer("nouveau")
        if texte_base is not False:
            self.m("base/importer", {"nom": "base.json", "texte": texte_base or TEXTE_BASE})

    def envoyer(self, action, **k):
        q = {"module": "prix_grues", "action": action, "etat": self.etat, "carnet": self.carnet, **k}
        r = json.loads(routeur.traiter(json.dumps(q)))
        self.r = r
        if r.get("ok") and "etat" in r:
            self.etat = r["etat"]
            self.carnet = r.get("carnet", self.carnet)
        return r

    def m(self, chemin, valeur):
        return self.envoyer("modifier", chemin=chemin.split("/") if isinstance(chemin, str) else chemin, valeur=valeur)

    @property
    def tout(self):
        r = self.r
        return (r.get("donnees") or "") + (r.get("resultat") or "") + "".join(v["svg"] for v in r.get("vues") or []) + (r.get("volets") or "")


def saisie_test(base, t):
    """La grue d'un test d'acceptation : ses postes retenus « Oui », les autres « Non » (comme test_prix_grues_moteur)."""
    g = next(g for g in base["grues"] if g["cas"] == t["cas"] and g["modele"] == t["modele"])
    s = K.nouvelle_grue("GT1", t["cas"], g["id"])
    if t.get("debut"):
        s["periode"] = {"mode": "dates", "debut": t["debut"], "fin": t["fin"]}
    elif t.get("duree_mois"):
        s["periode"] = {"mode": "mois", "mois": t["duree_mois"]}
    else:
        s["periode"] = {"mode": "jours", "jours": t["duree_jours"]}
    s["heures_jour"] = t["reglages"]["heures_grutier_par_jour"]
    s["hsc_m"] = t.get("hsc_m")
    if t.get("conduite"):
        s["conduite"] = t["conduite"]
    if t.get("fondation"):
        s["fondation"] = {"type": t["fondation"]["type"], "demolition": t["fondation"]["demolition"]}
    s["quantites"] = dict(t.get("quantites") or {})
    s["forces"] = {k: {"prix": v, "justification": "test d'acceptation"} for k, v in (t.get("prix_forces") or {}).items()}
    r = K.calculer(base, s, AUJ)
    s["choix"] = {ln["code"]: ("oui" if ln["code"] in t["postes_retenus"] else "non") for ln in r["lignes"]}
    return s


def test_n(base, n):
    return next(t for t in base["tests_acceptation"] if t["id"].startswith(f"T{n}"))


def grue_g004(e: Ecran, mois="1"):
    e.m("g/cas", "Grue tour - Loueur A")
    e.m("g/grue", "G004")
    if mois is not None:
        e.m("g/periode/mode", "mois")
        e.m("g/periode/mois", mois)


def texte_pdf(octets: bytes, *opts) -> str:
    p = subprocess.run(["pdftotext", *opts, "-", "-"], input=octets, capture_output=True)
    return p.stdout.decode("utf-8", "replace")


def pdf_de(r) -> bytes:
    return base64.b64decode(r["fichier"]["base64"]) if r.get("ok") and r.get("fichier") else b""


# ------------------------------------------------------------------ PG-02 · la durée nulle (non conservatif)
def pg02():
    print("== PG-02 · durée vide, nulle ou inversée : la période est manquante, le calcul INCOMPLET")
    base = charger()
    s = saisie_test(base, test_n(base, 1))
    s["periode"] = {"mode": "dates"}
    r = K.calculer(base, s, AUJ)
    chk("T1 sans dates : ancien « complet », 42 246 € (les forfaits seuls) et écusson Pas à jour ; nouveau INCOMPLET, la "
        "« Période de location » manquante, écusson Manquant, raison « période à saisir »",
        not r["complet"] and [m["code"] for m in r["manquants"]] == ["PERIODE"] and r["ecusson"] == E.MANQUANT
        and r["ecusson_raison"] == "période à saisir", (r["complet"], r["manquants"], r["ecusson"], r["ecusson_raison"]))
    chk("T1 sans dates : un point d'attention ciblé sur la période (ancien : aucun)",
        any(a["cible"] == "periode" and "Période à saisir" in a["texte"] for a in r["attention"]), r["attention"])
    s["periode"] = {"mode": "dates", "debut": "2025-09-01", "fin": "2025-08-01"}
    r = K.calculer(base, s, AUJ)
    chk("T1 du 01/09/2025 au 01/08/2025 (fin avant le début) : ancien complet, 0 mois, 42 246 € ; nouveau INCOMPLET (période)",
        not r["complet"] and r["manquants"][0]["code"] == "PERIODE", r["manquants"])
    s4 = saisie_test(base, test_n(base, 4))
    s4["periode"] = {"mode": "jours", "jours": 0}
    r4 = K.calculer(base, s4, AUJ)
    chk("T4 (MA) à 0 jour : ancien complet, 5 450 € (déplacement, ballast, fondation) ; nouveau INCOMPLET, période manquante",
        not r4["complet"] and r4["manquants"][0]["code"] == "PERIODE" and r4["ecusson"] == E.MANQUANT, r4["manquants"])
    s4["periode"] = {"mode": "jours", "jours": 1}
    r4 = K.calculer(base, s4, AUJ)
    chk("T4 (MA) à 1 jour : une durée, pas de période manquante (la garde ne vise que la durée nulle)",
        "PERIODE" not in [m["code"] for m in r4["manquants"]] and r4["complet"], r4["manquants"])
    # une note .stab abîmée : -40 jours en mode « jours » (l'écran refuse un nombre négatif, la note relue non)
    n = PG.normaliser({"grues": [{**s, "periode": {"mode": "jours", "jours": -40}}]})
    r = K.calculer(base, n["grues"][0], AUJ)
    neg = [ln["code"] for ln in r["lignes"] if (ln["total"] or 0) < 0]
    chk("T1 relu d'une note avec −40 jours : ancien 7 lignes à total NÉGATIF (32 448 €, « complet ») ; nouveau aucune (jours bornés "
        "à 0) et la période manquante", not neg and r["periode"]["jours"] == 0 and not r["complet"], (neg, r["periode"]["jours"]))
    # à l'écran : la fin avant le début est refusée ; un début tapé après la fin est gardé, et le calcul dit INCOMPLET
    t1 = test_n(base, 1)
    e = Ecran()
    e.m("g/cas", t1["cas"])
    e.m("g/grue", next(g["id"] for g in base["grues"] if g["cas"] == t1["cas"] and g["modele"] == t1["modele"]))
    e.m("g/periode/mode", "dates")
    e.m("g/periode/debut", "2025-09-01")
    e.m("g/periode/fin", "2026-05-01")
    e.m("g/periode/fin", "2025-08-01")
    chk("écran : une fin (01/08/2025) avant le début (01/09/2025) — ancien gardée avec une simple information ; nouveau REFUSÉE "
        "par un message, la fin d'avant (2026-05-01) gardée", "doit être après" in (e.r.get("message") or "")
        and e.etat["grues"][0]["periode"]["fin"] == "2026-05-01", (e.r.get("message"), e.etat["grues"][0]["periode"]))
    e.m("g/periode/debut", "2026-06-01")
    res = plat(e.r["resultat"])
    chk("écran : un début (01/06/2026) tapé après la fin — gardé (on décale une période) ; ancien total sans alerte ; nouveau "
        "« INCOMPLET – période à saisir », « Période de location » dans les prix manquants, « · incomplet » au résumé de la note",
        e.etat["grues"][0]["periode"]["debut"] == "2026-06-01" and "INCOMPLET – période à saisir" in res
        and "Période de location" in res and "incomplet" in (e.r["resume"]["statut"] or "") and 'href="#pg-periode"' in e.r["resultat"]
        and 'id="pg-periode"' in e.r["vues"][0]["svg"], (res[:300], e.r["resume"]))
    txt = plat(texte_pdf(pdf_de(e.envoyer("telecharger", quoi="note_pdf", infos={"nom": "Essai"}))))
    chk("le rapport PDF de cette grue : ancien « 0 mois » sans INCOMPLET ; nouveau « INCOMPLET – période à saisir »",
        "INCOMPLET – période à saisir" in txt and "Période de location" in txt, txt[:300])


# ------------------------------------------------------------------ PG-03 · le prix négatif (non conservatif)
def _rempli_avec(base, valeur):
    """Le fichier du Loueur A préparé, la location de G004 remplie par ``valeur`` (comme un loueur, avec openpyxl)."""
    _, o = FL.preparer(base, "Loueur A", 2027)
    wb = openpyxl.load_workbook(io.BytesIO(o))
    ws = wb["GRUES TOUR"]
    kr = next(r for r in range(1, ws.max_row + 1) if ws.cell(r, 1).value == "#cle")
    col = next(c for c in range(1, ws.max_column + 1) if ws.cell(kr, c).value == "location_jour_chassis_standard")
    lig = next(r for r in range(kr + 1, ws.max_row + 1) if ws.cell(r, 1).value == "G004")
    ws.cell(lig, col).value = valeur
    t = io.BytesIO()
    wb.save(t)
    return t.getvalue()


def pg03():
    print("== PG-03 · un prix négatif refusé (case de la base, fondation, fichier du loueur)")
    try:
        v = ED.lire_valeur("-50")
        chk("lire_valeur(« -50 ») : ancien −50,0 accepté ; nouveau refusé (« un prix ne peut pas être négatif »)", False, v)
    except ValueError as x:
        chk("lire_valeur(« -50 ») : ancien −50,0 accepté ; nouveau refusé (« un prix ne peut pas être négatif »)", "négatif" in str(x), str(x))
    e = Ecran()
    e.m("page", "base")
    e.m("b/grue/G004/location_jour_chassis_standard", "-50")
    g = B.grue(e.carnet[0], "G004")
    chk("Base des prix, G004 location « -50 » : ancien « Prix corrigé », la ligne Location à −1 000 € sur 1 mois ; nouveau un "
        "message, aucune correction écrite", "négatif" in (e.r.get("message") or "") and not (g.get("corrections") or {}),
        (e.r.get("message"), e.r.get("info"), g.get("corrections")))
    modele = g["modele"]
    e.m("page", "fondations")
    e.m("vf/demolition", "avec")
    e.m("vf/case", f"{modele}|Dalle sur sol")
    e.m("b/fond/corriger", "-1000")
    chk("Fondations, la case de G004 corrigée à « -1000 » : ancien « Prix de la fondation corrigé » (−1 000 €) ; nouveau un message, "
        "rien d'écrit", "négatif" in (e.r.get("message") or "") and not (e.carnet[0].get("fondations_corrections") or {}),
        (e.r.get("message"), e.carnet[0].get("fondations_corrections")))
    base = charger()
    lu = LL.lire(base, _rempli_avec(base, -50), "rempli.xlsx")
    ch = [c for c in lu["changements"] if c["id"] == "G004" and c["cle"] == "location_jour_chassis_standard"]
    nl = [c for c in lu["valeurs_non_lues"] if c["id"] == "G004" and c["cle"] == "location_jour_chassis_standard"]
    chk("fichier du loueur, −50 tapé (nombre) dans la location de G004 : ancien un CHANGEMENT coché par défaut (−50 appliqué) ; "
        "nouveau une valeur NON LUE (« -50 »), à saisir à la main", not ch and len(nl) == 1 and nl[0]["texte"] == "-50", (ch, nl))
    lu = LL.lire(base, _rempli_avec(base, "-50 €"), "rempli.xlsx")
    nl = [c for c in lu["valeurs_non_lues"] if c["id"] == "G004"]
    chk("… et « -50 € » (texte) : ancien changement −50 ; nouveau valeur non lue « -50 € »", len(nl) == 1 and nl[0]["texte"] == "-50 €", nl)
    chk("lire_entier(−3) (un parc) : ancien −3 ; nouveau ignoré (None)", LL.lire_entier(-3) is None, LL.lire_entier(-3))


# ------------------------------------------------------------------ PG-04 · les dates hors du mode « dates »
def pg04():
    print("== PG-04 · des dates restées dans la saisie en mode « Mois » ne s'affichent plus")
    reg = B.reglages(charger())
    p = P.periode({"mode": "mois", "mois": 3, "debut": "2025-09-01", "fin": "2026-05-01"}, reg, "T")
    chk("periode(mode mois, 3 mois, dates du 01/09/2025 au 01/05/2026 restées) : ancien début 2025-09-01, années [2025, 2026] ; "
        "nouveau pas de dates, aucune année", p["debut"] is None and p["fin"] is None and p["annees"] == [] and p["mois"] == 3.0, p)
    p = P.periode({"mode": "jours", "jours": 4, "debut": "2026-03-02", "fin": "2026-03-05"}, reg, "MA")
    chk("periode(MA, mode jours, 4 j, dates restées) : ancien début gardé ; nouveau sans dates, 4 jours",
        p["debut"] is None and p["jours"] == 4.0, p)
    e = Ecran()
    grue_g004(e, None)
    e.m("g/periode/mode", "dates")
    e.m("g/periode/debut", "2025-09-01")
    e.m("g/periode/fin", "2026-05-01")
    e.m("g/periode/mode", "mois")
    e.m("g/periode/mois", "3")
    barre = plat(re.search(r'<div class="pg-periode"[^>]*>.*?<span>(.*?)</span>', e.r["vues"][0]["svg"]).group(1))
    chk("écran G004, 3 mois après des dates : ancien barre « 01/09/25 → 01/05/26 · 3 mois » et l'alerte « Période sur 2025 et 2026 » ; "
        "nouveau « 3 mois · 60 j facturés », sans dates ni alerte", "→" not in barre and "3 mois" in barre and "Période sur" not in e.r["resultat"],
        barre)


# ------------------------------------------------------------------ PG-05 · « Annuler le dernier import »
def pg05():
    print("== PG-05 · « Annuler le dernier import » ne défait plus une correction faite après l'import")
    base = charger()
    lu = LL.lire(base, open(REMPLI, "rb").read(), "rempli.xlsx")
    IL.appliquer(base, lu, {}, {}, dt.date(2026, 11, 20), "", dt.date(2026, 11, 20))
    ref = ("grue", "G001", "location_jour_chassis_standard")
    ED.corriger(base, ref, "999", "après import", "TT", "2026-11-21")
    try:
        msg = IL.annuler_dernier(base)
    except ValueError as x:
        msg = "REFUS " + str(x)
    c = (B.grue(base, "G001").get("corrections") or {}).get("location_jour_chassis_standard")
    chk("import du fichier rempli, puis G001 corrigée à 999 €, puis « Annuler » : ancien « annulé » et la correction PERDUE (l'historique "
        "la garde) ; nouveau REFUSÉ par un message, la correction gardée", msg.startswith("REFUS") and "modifié" in msg
        and c and c["valeur"] == 999.0, (msg, c))
    ED.revenir(base, ref, "TT", "2026-11-22")
    try:
        msg = IL.annuler_dernier(base)
    except ValueError as x:
        msg = "REFUS " + str(x)
    chk("la correction défaite (« Revenir au prix du loueur »), l'annulation passe et la base revient à l'état d'avant l'import",
        "annulé" in msg and B.grue(base, "G001")["location_jour_chassis_standard"] == B.grue(charger(), "G001")["location_jour_chassis_standard"],
        msg)
    base = charger()
    IL.appliquer(base, LL.lire(base, open(REMPLI, "rb").read(), "rempli.xlsx"), {}, {}, dt.date(2026, 11, 20), "", dt.date(2026, 11, 20))
    try:
        msg = IL.annuler_dernier(base)
    except ValueError as x:
        msg = "REFUS " + str(x)
    chk("sans modification après l'import, l'annulation passe comme avant", "annulé" in msg, msg)


# ------------------------------------------------------------------ PG-06 · l'écusson d'une correction de fondation
def pg06():
    print("== PG-06 · une correction de fondation compte selon son année dans l'écusson du calcul")
    base = charger()
    g = B.grue(base, "G004")
    s = K.nouvelle_grue("GT1", g["cas"], "G004")
    s["periode"] = {"mode": "mois", "mois": 1}
    ED.corriger_fondation(base, g["modele"], "Dalle sur sol", True, "1000", date="2023-03-01")
    ED.corriger(base, ("grue", "G004", "location_jour_chassis_standard"), "1000", date="2023-03-01")
    r = K.calculer(base, s, AUJ)
    fd = next(ln for ln in r["lignes"] if ln["code"] == "FOND")
    lc = next(ln for ln in r["lignes"] if ln["code"] == "LOC")
    pf, pl = E.pour_ensemble(fd["ecusson"], fd["origine"], AUJ), E.pour_ensemble(lc["ecusson"], lc["origine"], AUJ)
    chk("G004, fondation corrigée le 01/03/2023 : ancien « Corrigé » sans année, pesant « À jour » dans le calcul ; nouveau année 2023, "
        "« Pas à jour » — comme la location corrigée le même jour", fd["ecusson"] == E.CORRIGE and fd["origine"]["annee"] == 2023
        and pf == E.PAS_A_JOUR and pl == E.PAS_A_JOUR, (fd["origine"]["annee"], pf, pl))


# ------------------------------------------------------------------ PG-07 · le taux de main-d'œuvre d'un retour
def pg07():
    print("== PG-07 · un retour de chantier chiffre sa main-d'œuvre au taux de SON année, sinon « non chiffrée »")
    r = {"total": 10000, "annee": 2024, "main_oeuvre": {"coffreur": [2, 3]}}
    c = F.cout_retour(r, {"taux_mo": {"2026": 60}})
    chk("retour 2024 (10 000 €, 2 hommes × 3 jours), taux connu pour 2026 seulement : ancien 12 880 € (2 × 3 × 8 × 60, le taux 2026) ; "
        "nouveau 10 000 €, « main-d'œuvre non chiffrée »", c == {"cout": 10000.0, "mo": 0.0, "mo_non_chiffree": True}, c)
    c = F.cout_retour(r, {"taux_mo": {"2024": 50, "2026": 60}})
    chk("… avec le taux 2024 (50 €/h) : 10 000 + 2 × 3 × 8 × 50 = 12 400 € (inchangé)", c["cout"] == 12400.0 and not c["mo_non_chiffree"], c)


# ------------------------------------------------------------------ PG-08 · la carte d'un retour actualisé
def pg08():
    print("== PG-08 · la carte d'un retour dit son coût ACTUALISÉ (celui de la moyenne, du minimum, du maximum)")
    b = charger()
    modele = B.grue(b, "G004")["modele"]
    b.setdefault("reglages", {})["taux_actualisation"] = 3
    b["retours_fondations"] = [
        {"id": "R1", "sorte": "realisation", "grue": modele, "type": "Dalle sur sol", "chantier": "Chantier 2024", "repere": "GT1",
         "annee": 2024, "statut": "validé", "total": 14400, "demolition_comprise": True, "main_oeuvre": {}},
        {"id": "R2", "sorte": "realisation", "grue": modele, "type": "Dalle sur sol", "chantier": "Chantier 2026", "repere": "GT1",
         "annee": 2026, "statut": "validé", "total": 14000, "demolition_comprise": True, "main_oeuvre": {}}]
    e = Ecran(json.dumps(b))
    e.m("page", "fondations")
    e.m("vf/demolition", "avec")
    e.m("vf/case", f"{modele}|Dalle sur sol")
    res = plat(re.sub(r"<[^>]+>", " ", e.r["resultat"]))
    chk("deux retours validés (2024 : 14 400 € ; 2026 : 14 000 €), 3 %/an : ancien carte « Coût 14 400 € » à côté d'un maximum de "
        "15 277 € ; nouveau « Coût 14 400 € · actualisé 15 277 € » (le maximum), « 14 000 € » sans actualisation",
        "14 400 € · actualisé 15 277 €" in res and "Maximum 15 277 €" in res and "14 000 € · actualisé" not in res, res[:600])


# ------------------------------------------------------------------ PG-09 · les réglages sans effet
def pg09():
    print("== PG-09 · le seuil d'écart à 0 compte ; « Relance » et les compteurs des demandes ne font plus semblant")
    base = charger()
    loc = B.grue(base, "G004")["location_jour_chassis_standard"]
    hausse = round(loc * 1.05, 2)        # la location de G004 relevée de 5 % par le loueur
    fichier = base64.b64encode(_rempli_avec(base, hausse)).decode()
    nb = {}
    for seuil in ("15", "0"):
        e = Ecran()
        e.m("page", "base")
        e.m("b/reglage/seuil_ecart", seuil)
        e.m("imp/fichier", {"nom": "hausse.xlsx", "base64": fichier})
        nb[seuil] = e.r["vues"][0]["svg"].count('<tr class="fort">')
    chk("une hausse de 5 % de la location de G004 : non surlignée au seuil de 15 % ; au seuil réglé à 0 % — ancien non surlignée "
        "(le 0 devenait 15) ; nouveau surlignée", nb == {"15": 0, "0": 1}, nb)
    e = Ecran()
    e.m("page", "base")
    e.m("vb/tableau", "reglages")
    chk("les Réglages : ancien un champ « Relance d'une demande » lu nulle part ; nouveau absent",
        "b/reglage/delai_relance" not in e.r["vues"][0]["svg"], "présent")
    e.m("page", "fondations")
    res = plat(re.sub(r"<[^>]+>", " ", e.r["resultat"]))
    chk("Fondations, sans case : ancien « Demandes en cours 0 · À relancer 0 » écrits en dur ; nouveau « Demandes au chantier bientôt »",
        "Demandes en cours" not in res and "À relancer" not in res and "Demandes au chantier bientôt" in res, res[:300])


# ------------------------------------------------------------------ PG-10 · les réglages par année
def pg10():
    print("== PG-10 · un réglage par année illisible ne l'efface plus ; des congés inversés ou illisibles sont refusés")
    e = Ecran()
    e.m("page", "base")
    e.m("b/reglage/prix_kwh/2026", "0,3")
    e.m("b/reglage/prix_kwh/2026", "abc")
    chk("prix du kWh 2026 : 0,3 puis « abc » — ancien « Réglage enregistré » et la valeur 2026 EFFACÉE ; nouveau un message, 0,3 gardé",
        "un nombre" in (e.r.get("message") or "") and (e.carnet[0]["reglages"].get("prix_kwh") or {}).get("2026") == 0.3,
        (e.r.get("message"), e.carnet[0]["reglages"].get("prix_kwh")))
    e.m("b/reglage/prix_kwh/2026", "")
    chk("… vidé, il s'efface (comme avant)", "2026" not in (e.carnet[0]["reglages"].get("prix_kwh") or {}), e.carnet[0]["reglages"].get("prix_kwh"))
    e.m("b/reglage/conges/2026", "2026-08-07 → 2026-07-20")
    chk("congés 2026 « 2026-08-07 → 2026-07-20 » (inversés) : ancien enregistrés puis écartés en silence (43 jours ouvrables du 01/07 au "
        "01/09/2026, comme sans congés) ; nouveau refusés par un message", "désordre" in (e.r.get("message") or "")
        and not (e.carnet[0]["reglages"].get("conges") or {}).get("2026"), (e.r.get("message"), e.carnet[0]["reglages"].get("conges")))
    e.m("b/reglage/conges/2026", "2026-07-20 → 2026-08-07; bidon")
    chk("congés « 2026-07-20 → 2026-08-07; bidon » : ancien « bidon » perdu sans message ; nouveau refusé, « bidon » nommé",
        "bidon" in (e.r.get("message") or "") and not (e.carnet[0]["reglages"].get("conges") or {}).get("2026"), e.r.get("message"))
    e.m("b/reglage/conges/2026", "2026-07-20 → 2026-08-07")
    n = P.jours_ouvrables(dt.date(2026, 7, 1), dt.date(2026, 9, 1), P.conges_de(B.reglages(e.carnet[0])))
    chk("une période juste est enregistrée et retire ses jours (43 → 29 jours ouvrables du 01/07 au 01/09/2026)", n == 29, n)


# ------------------------------------------------------------------ PG-11 · le parc corrigé
def pg11():
    print("== PG-11 · corriger le parc dans la Base des prix compte dans le calcul ; 0 s'écrit « 0 »")
    e = Ecran()
    e.m("page", "base")
    e.m("b/grue/G004/nb_disponibles", "0")
    chk("G004 « disponibles » corrigé à 0 : ancien message « Prix corrigé » ; nouveau « Parc corrigé »",
        (e.r.get("info") or "").startswith("Parc corrigé"), e.r.get("info"))
    case = re.search(r'data-chemin="b/grue/G004/nb_disponibles" data-coller="[^"]*" value="([^"]*)"', e.r["vues"][0]["svg"])
    chk("… la case du tableau : ancien « compris » ; nouveau « 0 »", case is not None and case.group(1) == "0", case and case.group(1))
    e.m("page", "calcul")
    grue_g004(e)
    chk("le calcul de G004 : ancien aucune alerte et « Parc … » sans les disponibles ; nouveau « Parc : le loueur indique 0 grue "
        "disponible » et « disponibles : 0 »", "0 grue disponible" in e.r["resultat"] and "disponibles : 0" in plat(e.r["donnees"]),
        plat(e.r["donnees"])[:200])


# ------------------------------------------------------------------ PG-12 · la ligne libre en main-d'œuvre
def pg12():
    print("== PG-12 · une ligne libre se classe en main-d'œuvre depuis l'écran")
    e = Ecran()
    grue_g004(e)
    e.m("g/libres/+", "1")
    e.m("g/libres/0/libelle", "Grutier de remplacement")
    e.m("g/libres/0/prix", "1000")
    chk("la ligne libre : ancien aucune case pour la classer (toujours en matériel) ; nouveau la case « MO » (g/libres/0/mo)",
        'data-chemin="g/libres/0/mo"' in e.r["vues"][0]["svg"], "absente")
    r0 = K.calculer(e.carnet[0], e.etat["grues"][0], AUJ)
    e.m("g/libres/0/mo", True)
    r1 = K.calculer(e.carnet[0], e.etat["grues"][0], AUJ)
    chk("cochée : 1 000 € passent du matériel à la main-d'œuvre, le total inchangé",
        abs((r1["main_oeuvre"] - r0["main_oeuvre"]) - 1000) < 1e-6 and abs((r0["materiel"] - r1["materiel"]) - 1000) < 1e-6
        and r1["total"] == r0["total"] and 'data-chemin="g/libres/0/mo" aria-label="Main-d\'œuvre" checked' in e.r["vues"][0]["svg"],
        (r0["materiel"], r1["materiel"], r0["main_oeuvre"], r1["main_oeuvre"]))


# ------------------------------------------------------------------ PG-13 · l'encadré « Ce qui est calculé »
def pg13():
    print("== PG-13 · l'encadré « Ce qui est calculé » suit la logique et les réglages")
    ma = TX.ce_qui_est_calcule("MA")
    chk("MA (comptée en jours) : ancien « Mois = … Jours facturés = mois × 20 » en tête ; nouveau sans la ligne des mois",
        not any("Jours facturés = mois" in l for l in ma), ma[0])
    e = Ecran()
    e.m("page", "base")
    e.m("b/reglage/jours_par_mois", "21,5")
    e.m("b/reglage/heures_normales", "9")
    e.m("page", "calcul")
    t1 = test_n(charger(), 1)
    e.m("g/cas", t1["cas"])
    e.m("g/grue", "G004")
    e.m("g/periode/mode", "mois")
    e.m("g/periode/mois", "2")
    vol = plat(e.r["volets"])
    chk("réglages 21,5 j/mois et 9 h : ancien encadré « mois × 20 » et « au-delà de 8 h » (les hypothèses disant × 21,5) ; nouveau "
        "« mois × 21,5 », « au-delà de 9 h »", "mois × 21,5" in vol and "au-delà de 9 h par jour" in vol and "mois × 20." not in vol
        and "au-delà de 8 h" not in vol, re.findall(r"mois × [\d,]+|au-delà de \d+ h", vol))
    chk("… et l'aide du champ du grutier : « au-delà de 9 h »", "au-delà de 9 h, heures supplémentaires" in plat(e.r["donnees"]))
    txt = plat(texte_pdf(pdf_de(e.envoyer("telecharger", quoi="note_pdf", infos={"nom": "Essai"}))))
    chk("le rapport PDF : « Jours facturés = mois × 21,5 » et « au-delà de 9 h » (ancien × 20, 8 h)",
        "mois × 21,5" in txt and "au-delà de 9 h" in txt, re.findall(r"mois × [\d,]+|au-delà de \d+ h", txt))


# ------------------------------------------------------------------ PG-14 · la présentation « ? »
def pg14():
    print("== PG-14 · la présentation ne promet plus une fonction pas encore faite")
    e = Ecran()
    vol = plat(re.sub(r"<[^>]+>", " ", e.r["volets"]))
    chk("présentation : ancien « on leur envoie un fichier Excel pré-rempli » et le cycle « Fondations » sans réserve ; nouveau "
        "« (bientôt) » dans le paragraphe et « Fondations (bientôt) »", "avec les montants (bientôt)" in vol and "Fondations (bientôt)" in vol,
        vol[vol.find("D'où") if "D'où" in vol else 0:][:300])


# ------------------------------------------------------------------ PG-15 · la raison de l'écusson quand tout est forcé
def pg15():
    print("== PG-15 · l'écusson d'un calcul tout forcé dit pourquoi")
    base = charger()
    s = K.nouvelle_grue("GT1", "Grue tour - Loueur A", "G004")
    s["periode"] = {"mode": "mois", "mois": 1}
    r = K.calculer(base, s, AUJ)
    s["forces"] = {ln["code"]: {"prix": 1, "justification": "x"} for ln in r["lignes"] if ln["retenu"]}
    r = K.calculer(base, s, AUJ)
    chk("G004, chaque prix retenu forcé : ancien « À vérifier · 0 prix à vérifier » ; nouveau « À vérifier · tous les prix retenus sont forcés »",
        r["ecusson"] == E.A_VERIFIER and r["ecusson_raison"] == "tous les prix retenus sont forcés", r["ecusson_raison"])


# ------------------------------------------------------------------ PG-16 · le rapport du projet
def _mots(octets: bytes) -> list:
    """[(mot, xMin, yMin, xMax)] de la page de synthèse, la deuxième (pdftotext -bbox) : ce que l'œil voit, à sa place. (01/01/2027, la
    suite SUIT : la première page est la garde, commune à toutes les notes)"""
    h = texte_pdf(octets, "-bbox", "-f", "2", "-l", "2")
    return [(m.group(5), float(m.group(1)), float(m.group(2)), float(m.group(3)))
            for m in re.finditer(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>', h)]


def pg16():
    print("== PG-16 · le rapport du projet : le nombre de grues, la durée lisible, « Total » et « Écusson » décollés")
    base = charger()
    e = Ecran()
    t1 = test_n(base, 1)
    e.m("g/cas", t1["cas"])
    e.m("g/grue", next(g["id"] for g in base["grues"] if g["cas"] == t1["cas"] and g["modele"] == t1["modele"]))
    e.m("g/periode/mode", "dates")
    e.m("g/periode/debut", t1["debut"])
    e.m("g/periode/fin", t1["fin"])
    y = {m[0]: m[2] for m in reversed(_mots(pdf_de(e.envoyer("telecharger", quoi="note_pdf", infos={"nom": "Essai"}))))}
    haut, bas = (round(y.get(b_, 0) - y.get(a_, 0), 1) for a_, b_ in (("Catalogue", "HYPOTHÈSES"), ("HYPOTHÈSES", "Mois")))
    chk("le rapport d'une grue : un titre est plus près de ce qu'il annonce que du bloc du dessus — ancien 14 pt au-dessus, 16 au-dessous",
        haut > bas + 4 > 4, (haut, bas))
    e.envoyer("ajouter")
    e.m("g/grue", "G005")
    e.envoyer("ajouter")              # une troisième grue, sans modèle
    resume = e.envoyer("calculer").get("resume") or {}
    o = pdf_de(e.envoyer("telecharger", quoi="rapport_projet", infos={"nom": "Essai"}))
    p1 = plat(texte_pdf(o, "-layout", "-f", "2", "-l", "2"))
    chk("projet de 3 grues dont une sans modèle : ancien titre « Rapport du projet · 3 grues » (l'accueil dit 2) ; nouveau « · 2 grues »",
        "Rapport du projet · 2 grues" in p1 and resume.get("gouvernant") == "2 grues", (p1[:200], resume))
    chk("la colonne Période : ancien « 01/09/2025 → 01/05/2026 · 8 … » (la durée coupée) ; nouveau « … · 8 mois » lisible",
        "01/09/2025 → 01/05/2026 · 8 mois" in p1, re.findall(r"01/09/2025[^\n]{0,40}", p1))
    mots = _mots(o)
    ec = next((m for m in mots if m[0] == "Écusson"), None)
    tot = next((m for m in mots if m[0] == "Total" and ec and abs(m[2] - ec[2]) < 1), None)
    ecart = ec[1] - tot[3] if ec and tot else None
    chk(f"l'en-tête : l'écart entre « Total » et « Écusson » — ancien 3 pt (collés) ; nouveau {ecart if ecart is None else round(ecart, 1)} pt (≥ 8)",
        ecart is not None and ecart >= 8, (tot, ec))


# ------------------------------------------------------------------ PG-17 · les montants et la colonne Qté
def pg17():
    print("== PG-17 · deux décimales quand il y en a ; la quantité et son unité tiennent dans leur colonne")
    v = [PC.euros(3753.6, 2), PC.euros(633.6, 2), PC.euros(382.08, 2), PC.euros(12.0, 2), PC.euros(-0.5, 2)]
    chk("euros(3 753,6), (633,6), (382,08), (12), (−0,5) à 2 décimales : ancien « 3 753,6 € », « 633,6 € » à côté de « 382,08 € » ; "
        "nouveau « 3 753,60 € », « 633,60 € », « 382,08 € », « 12 € », « −0,50 € » (le signe « − » de l'écran : lot DH, T2)",
        v == [f"3{FINE}753,60{NBSP}€", f"633,60{NBSP}€", f"382,08{NBSP}€", f"12{NBSP}€", f"−0,50{NBSP}€"], v)
    from ndc_pdf.kit import Doc
    d = Doc(os.path.join(tempfile.gettempdir(), "pg17_mesure.pdf"), RP.A4)
    base = charger()
    w = RP.COLONNES[1][1]
    trop = []
    for n in (1, 2, 3, 4):
        r = K.calculer(base, saisie_test(base, test_n(base, n)), AUJ)
        for ln in r["lignes"]:
            if ln["retenu"]:
                q = RP._cellules(ln)[1]
                if d.w(q, RP.F, 8.3) > w - 3:
                    trop.append((q, round(d.w(q, RP.F, 8.3), 1)))
    chk(f"T1 à T4 : chaque quantité et son unité tient dans la colonne Qté ({w:g} pt) — ancien 40 pt, « 1 300 kWh/mois » (55,5 pt) "
        "débordait ; nouveau aucune", not trop, trop)


# ------------------------------------------------------------------ PG-18 · l'infobulle du menu des grues
def pg18():
    print("== PG-18 · l'infobulle du menu des grues n'est plus doublement échappée")
    e = Ecran()
    grue_g004(e, None)
    t = e.tout
    chk("G004 ouverte : ancien « (&amp;gt; 39m HSC) » dans l'infobulle (on lit « &gt; ») ; nouveau « (&gt; 39m HSC) » (on lit « > »)",
        "&amp;gt;" not in t and "Ouvert : GT1 · 125 EC-B 6 Litronic (&gt; 39m HSC)" in t, re.findall(r"Ouvert : [^\"]*", t)[:2])


# ------------------------------------------------------------------ PG-19 · les messages de refus
def pg19():
    print("== PG-19 · des messages justes, aucune saisie arrondie en silence")
    e = Ecran()
    grue_g004(e)
    e.m("g/hsc_m", "abc")
    chk("HSC « abc » : ancien « … laisser le champ vide pour la valeur automatique » (il n'y en a pas) ; nouveau « « abc » n'est pas un nombre »",
        (e.r.get("message") or "") == "« abc » n'est pas un nombre", e.r.get("message"))
    e.m("g/libres/+", "1")
    e.m("g/libres/0/prix", "abc")
    chk("prix d'une ligne libre « abc » : de même", (e.r.get("message") or "") == "« abc » n'est pas un nombre", e.r.get("message"))
    e.m("g/forces/MONT/prix", "beaucoup")
    chk("un prix forcé « beaucoup » garde « laisser le champ vide pour la valeur automatique » (vide : le prix de la base)",
        "valeur automatique" in (e.r.get("message") or ""), e.r.get("message"))
    e.m("g/butees", "2,7")
    chk("butées « 2,7 » : ancien enregistré 2 sans message ; nouveau refusé (« un nombre entier »)",
        "entier" in (e.r.get("message") or "") and e.etat["grues"][0].get("butees") is None, (e.r.get("message"), e.etat["grues"][0].get("butees")))
    e.m("g/telescopage/nombre", "2,9")
    chk("télescopages « 2,9 » : ancien 2 (un forfait de moins) ; nouveau refusé", "entier" in (e.r.get("message") or "")
        and (e.etat["grues"][0].get("telescopage") or {}).get("nombre") == 0, (e.r.get("message"), e.etat["grues"][0].get("telescopage")))
    e.m("b/reglage/prix_kwh/abc", "0,3")
    chk("un réglage d'une année « abc » (chemin forgé) : ancien « invalid literal for int() with base 10: 'abc' » ; nouveau « année illisible »",
        (e.r.get("message") or "") == "année illisible", e.r.get("message"))


# ------------------------------------------------------------------ PG-20 · la base JSON importée
def pg20():
    print("== PG-20 · une base JSON sans identifiant, sans code ou aux réglages illisibles est refusée à l'import")
    cas = []
    b = charger()
    del b["grues"][0]["id"]
    cas.append(("une grue sans « id »", b, "identifiant", "importée (59 grues) puis « KeyError : 'id' » sur chaque page"))
    b = charger()
    b["grues"][1]["id"] = b["grues"][0]["id"]
    cas.append(("deux grues au même « id »", b, "l’identifiant", "importée"))
    b = charger()
    del b["postes"][0]["code"]
    cas.append(("un poste sans « code »", b, "code", "importée puis « KeyError : 'code' »"))
    b = charger()
    b["reglages"] = {"jours_par_mois": "vingt"}
    cas.append(("le réglage jours_par_mois = « vingt »", b, "jours_par_mois", "« ValueError : could not convert string to float »"))
    for nom, b, mot, ancien in cas:
        e = Ecran(False)
        e.m("base/importer", {"nom": "b.json", "texte": json.dumps(b)})
        chk(f"{nom} : ancien {ancien} ; nouveau refusée par un message clair, aucune base écrite", mot in (e.r.get("message") or "")
            and e.carnet == [], (e.r.get("message"), e.r.get("info"), len(e.carnet)))
    e = Ecran()
    chk("la base de test, elle, s'importe toujours", (e.r.get("info") or "").startswith("Base des prix importée") and len(e.carnet) == 1,
        e.r.get("message"))


# ------------------------------------------------------------------ PG-24 · l'année du fichier à préparer
def pg24():
    print("== PG-24 · « Préparer le fichier » suit le mois du rappel, comme « À faire »")
    b = charger()
    b["reglages"] = {"mois_rappel": 9}
    sept = dt.date(2026, 9, 15)
    af = [x["texte"] for x in D.a_faire(b, sept) if "fichier des prix" in x["texte"]]
    try:
        PG.AUJOURDHUI = sept
        e = Ecran(json.dumps(b))
        e.m("page", "base")
        e.m("vb/loueur", "Loueur A")
        res = e.r["resultat"]
    finally:
        PG.AUJOURDHUI = AUJ
    chk("rappel réglé en septembre, le 15/09/2026 : « À faire » annonce le fichier 2027 ; le bouton — ancien « Préparer le fichier 2026 » "
        "(novembre en dur) ; nouveau « Préparer le fichier 2027 »", af and all("2027" in x for x in af) and "Préparer le fichier 2027" in res
        and "Préparer le fichier 2026" not in res, (af[:1], re.findall(r"Préparer le fichier \d{4}", res)))
    chk("sans réglage : l'année suivante à partir de novembre (14/11/2026 → 2027 ; 31/10/2026 → 2026), comme avant",
        FL.annee_par_defaut(AUJ) == 2027 and FL.annee_par_defaut(dt.date(2026, 10, 31)) == 2026)


# ------------------------------------------------------------------ PG-27 · le classeur piégé
def pg27():
    print("== PG-27 · un classeur trop gros une fois décompressé est refusé avant d'être lu")
    # un classeur VALIDE, dont la feuille fait 40 Mo une fois décompressée (des blancs : le lecteur d'avant la lisait entière)
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    nr = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    t = io.BytesIO()
    with zipfile.ZipFile(t, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="{nr}"><sheets><sheet name="F" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{nr}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>'.encode() + b" " * (40 * 1024 * 1024)
                   + b"</sheetData></worksheet>")
    o = t.getvalue()
    try:
        X.lire(o)
        chk(f"une archive de {len(o) // 1024} ko qui fait 40 Mo décompressée : ancien lue entière (40 Mo en mémoire) ; nouveau refusée", False)
    except X.ClasseurIllisible as x:
        chk(f"une archive de {len(o) // 1024} ko qui fait 40 Mo décompressée : ancien lue entière (40 Mo en mémoire) ; nouveau refusée "
            "(« trop gros une fois décompressé »)", "trop gros" in str(x), str(x))
    try:
        LL.lire(charger(), o, "piege.xlsx")
        chk("… et par la relecture du fichier d'un loueur (un message, pas un blocage)", False)
    except LL.FichierRefuse as x:
        chk("… et par la relecture du fichier d'un loueur (un message, pas un blocage)", "trop gros" in str(x), str(x))
    lu = LL.lire(charger(), open(REMPLI, "rb").read(), "rempli.xlsx")
    chk("le fichier rempli de test se lit toujours (9 changements)", lu["resume"]["changements"] == 9, lu["resume"])


# ------------------------------------------------------------------ K5.3d · l'écriture des nombres (lot DH, étape 4, P11)
# un arrondi PROPRE au module, lu dans l'ARBRE du code (ni un commentaire ni une docstring) : une f-string « :.Nf » ou « :g »,
# un appel de round(), un « %.Nf » ; une coordonnée ou une largeur de DESSIN (un attribut SVG, une largeur de style) n'est
# pas un nombre lu : elle est nommée et exclue par sa nature
_DESSIN = re.compile(r"<svg|<circle|<path|style=\"width:")


def _arrondis_propres(chemin: str) -> list:
    import ast
    texte = open(chemin, encoding="utf-8").read()
    lignes = texte.splitlines()
    vus = []
    for n in ast.walk(ast.parse(texte)):
        propre = ((isinstance(n, ast.FormattedValue) and n.format_spec is not None
                   and re.search(r"[fg]'?\)?$", ast.unparse(n.format_spec).rstrip("'\"")))
                  or (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "round")
                  or (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod) and isinstance(n.left, ast.Constant)
                      and isinstance(n.left.value, str) and re.search(r"%[\d.]*[fg]", n.left.value)))
        if propre and not _DESSIN.search(lignes[n.lineno - 1]):
            vus.append(f"{os.path.relpath(chemin, RACINE_MOTEUR)}:{n.lineno} {lignes[n.lineno - 1].strip()[:80]}")
    return vus


def k53d():
    print("== K5.3d · l'arrondi délégué, la mise en forme gardée ; chaque appel classé saisie, quantité ou résultat (lot DH)")
    from api_web import commun as C
    cas = [(0.125, 2), (2.675, 2), (12.005, 2), (12.005, 3), (12.25, 1), (8.125, 2), (1234.5, 2), (1234567.891, 3), (-0.875, 3),
           (0.0004, 3), (None, 2), (160.125, 1)]
    ecran = [PC.nombre(x, n) for x, n in cas]
    moteur = [K._fr(x, n) for x, n in cas]
    site = ["—" if x is None else C.saisie(x, 0, n) for x, n in cas]
    chk("les copies NOMMÉES prix_grues_commun.nombre (écran) et calcul._fr (moteur) écrivent pareil, par l'écrivain du site "
        "(commun.saisie : demi vers l'extérieur, milliers à l'espace fine, « − ») : ancien « 0,12 » pour 0,125 et « 12,2 » pour "
        "12,25 (au pair), « 1 234,5 » à l'espace ordinaire au moteur ; nouveau « 0,13 », « 12,3 », « 1 234,5 »",
        ecran == moteur == site and ecran[0] == "0,13" and ecran[4] == "12,3" and ecran[6] == f"1{FINE}234,5", list(zip(ecran, moteur)))
    fichiers = sorted([os.path.join(RACINE_MOTEUR, "api_web", f) for f in os.listdir(os.path.join(RACINE_MOTEUR, "api_web"))
                       if f.startswith("prix_grues") and f.endswith(".py")]
                      + [os.path.join(RACINE_MOTEUR, "grues", "prix", f) for f in os.listdir(os.path.join(RACINE_MOTEUR, "grues", "prix"))
                         if f.endswith(".py")])
    vus = [v for f in fichiers for v in _arrondis_propres(f)]
    chk(f"aucun arrondi PROPRE au module dans {len(fichiers)} fichiers (api_web/prix_grues*.py, grues/prix/*.py ; les coordonnées "
        "de dessin exclues) : ancien 7 (nombre, euros ×2, _fr, le 3e formateur « {v:g} », pct_a_jour, ecart_pct) ; nouveau 0",
        len(fichiers) > 15 and not vus, vus)
    t = [TX._nombre(x, 20) for x in (21.5, 8.125, 1234.5, 20, None, -3)]
    chk("le 3e formateur (prix_grues_textes._nombre, un RÉGLAGE) écrit par nombre(x, SAISIE) : ancien « 1234,5 » (« {v:g} », sans "
        "les milliers) ; nouveau « 21,5 », « 8,125 », « 1 234,5 », « 20 », et le défaut pour un réglage vide ou négatif",
        t == ["21,5", "8,125", f"1{FINE}234,5", "20", "20", "20"], t)
    q = [K.quantite(x, n) for x, n in ((160.125, 1), (8 + 15 / 31, 1), (160.125 / 20 * 20, 1), (32.025, 2), (8.0, 1), (12.5 / 3, 2))]
    chk("une DURÉE ou une QUANTITÉ : telle que saisie sur le millième (160,125 j ; 160,125/20×20), un résultat à nd sinon "
        "(8 + 15/31 mois → « 8,5 » ; 12,5/3 → « 4,17 ») : ancien « 160,1 », « 160,12 » ; nouveau « 160,125 »",
        q == ["160,125", "8,5", "160,125", "32,025", "8", "4,17"] and [PC.quantite(x, n) for x, n in ((160.125, 1), (8 + 15 / 31, 1))] == q[:2], q)
    base = charger()
    v = [(K.variante_hsc(base, B.grue(base, g), h) or {}).get("texte") for g, h in (("G004", 38.996), ("G004", 38.9996), ("G003", 39.0004),
                                                                                    ("G004", 25))]
    chk("la HSC SAISIE dans la phrase de sa variante, telle que saisie, départagée de la limite si besoin (f_ecart) : ancien « HSC 39 m "
        "≤ 39 m » pour 38,996 et 38,9996 ; nouveau « HSC 38,996 m ≤ 39 m », « HSC 38,9996 m ≤ 39 m », « HSC 39,0004 m > 39 m »",
        v == ["HSC 38,996 m ≤ 39 m : la variante max. 39 m suffit", "HSC 38,9996 m ≤ 39 m : la variante max. 39 m suffit",
              "HSC 39,0004 m > 39 m : prendre la variante > 39 m", "HSC 25 m ≤ 39 m : la variante max. 39 m suffit"], v)
    e = [PC.euros(521.625, 2), PC.euros(30263.625, 2), PC.euros(12.5), PC.prix_unitaire(12.345), PC.prix_unitaire(0.125)]
    chk("un MONTANT au centime, demi vers l'extérieur ; un prix SAISI tel que gardé : ancien « 521,62 € », « 30 263,62 € » (round, au "
        "pair), « 12,35 € » pour un prix saisi 12,345 ; nouveau « 521,63 € », « 30 263,63 € », « 13 € », « 12,345 € », « 0,125 € »",
        e == [f"521,63{NBSP}€", f"30{FINE}263,63{NBSP}€", f"13{NBSP}€", f"12,345{NBSP}€", f"0,125{NBSP}€"], e)


SECTIONS = {"PG-02": pg02, "PG-03": pg03, "PG-04": pg04, "PG-05": pg05, "PG-06": pg06, "PG-07": pg07, "PG-08": pg08,
            "PG-09": pg09, "PG-10": pg10, "PG-11": pg11, "PG-12": pg12, "PG-13": pg13, "PG-14": pg14, "PG-15": pg15,
            "PG-16": pg16, "PG-17": pg17, "PG-18": pg18, "PG-19": pg19, "PG-20": pg20, "PG-24": pg24, "PG-27": pg27, "K5.3d": k53d}

# chaque correction retirée sur une copie du code : (identifiant, fichier, texte corrigé, texte d'avant)
MUTATIONS = [
    ("PG-02", "grues/prix/calcul.py", '    if c.duree_nulle:\n        out["manquants"].insert(0, dict(MANQUANT_PERIODE))\n', ""),
    ("PG-02", "grues/prix/periode.py", 'max(0.0, _nombre(saisie.get("jours"), 0.0) or 0.0)', '(_nombre(saisie.get("jours"), 0.0) or 0.0)'),
    ("PG-02", "api_web/prix_grues.py", "                        raise ValueError(t)", "                        return t"),
    ("PG-03", "grues/prix/edition.py", "    if n == V.NOMBRE and v < 0:", "    if False:"),
    ("PG-03", "grues/prix/lecture_loueur.py", "        return (v, None) if v >= 0 else (None, str(_entier_si_possible(v)))", "        return v, None"),
    ("PG-03", "grues/prix/lecture_loueur.py", "    if n == V.TEXTE or (n == V.NOMBRE and x < 0):", "    if n == V.TEXTE:"),
    ("PG-04", "grues/prix/periode.py", "        debut = fin = None", "        pass"),
    ("PG-05", "grues/prix/import_loueur.py", "    if modifies:", "    if False:"),
    ("PG-06", "grues/prix/calcul.py", '"annee": k.get("annee") if k["origine"] == "correction" else None,', '"annee": None,'),
    ("PG-07", "grues/prix/fondations.py", '    t = (reglages.get("taux_mo") or {}).get(str(a))\n    return float(t) if V.est_nombre(t) else None',
     '    t = B.par_annee(reglages.get("taux_mo"), a)\n    return t["valeur"] if t else None'),
    ("PG-08", "api_web/prix_grues_fondations.py", '_kv("Coût", C.esc(cout))', '_kv("Coût", C.esc(PC.euros(r[cote])))'),
    ("PG-09", "api_web/prix_grues_echange.py", "    seuil = float(v) if V.est_nombre(v) else 15.0", "    seuil = float(v or 15)"),
    ("PG-09", "api_web/prix_grues_base.py", '+ champ("seuil_ecart", "%") + champ("mois_rappel", "mois"))',
     '+ champ("seuil_ecart", "%") + C.ligne("Relance", _num_agir("b/reglage/delai_relance", r.get("delai_relance"), "j")) + champ("mois_rappel", "mois"))'),
    ("PG-09", "api_web/prix_grues_fondations.py", '+ _kv("Demandes au chantier", "bientôt"))', '+ _kv("Demandes en cours", "0") + _kv("À relancer", "0"))'),
    ("PG-10", "grues/prix/edition.py", "    if cle in (\"prix_kwh\", \"taux_mo\"):\n        if annee is None:\n            raise ValueError(\"année manquante\")\n"
     "        t = dict(r.get(cle) or {})\n        if valeur is None or (isinstance(valeur, str) and not valeur.strip()):",
     "    if cle in (\"prix_kwh\", \"taux_mo\"):\n        if annee is None:\n            raise ValueError(\"année manquante\")\n"
     "        t = dict(r.get(cle) or {})\n        if valeur is None or (isinstance(valeur, str) and not valeur.strip()) or (isinstance(valeur, str) and V.lire_nombre(valeur) is None):"),
    ("PG-10", "grues/prix/edition.py", "            if not du or not au or au < du:", "            if False:"),
    ("PG-10", "api_web/prix_grues_base.py", "            if faux is not None:\n                raise ValueError(f\"« {faux[:40]} » : une période s'écrit « du → au »\")\n"
     "            v = [[x.strip() for x in p.split(\"→\")] for p in morceaux]",
     "            v = [[x.strip() for x in p.split(\"→\")] for p in morceaux if \"→\" in p]"),
    ("PG-11", "grues/prix/calcul.py", '    nd = B.prix_grue(c.g, "nb_disponibles")["valeur"]', '    nd = c.g.get("nb_disponibles")'),
    ("PG-11", "grues/prix/edition.py", "'Parc corrigé' if parc else 'Prix corrigé'", "'Prix corrigé'"),
    ("PG-11", "api_web/prix_grues_base.py", "    if cle in CHAMPS_PARC and V.est_nombre(v):", "    if False:"),
    ("PG-11", "api_web/prix_grues_calcul.py", '    n, d = B.prix_grue(g, "nb_grues_chez_loueur")["valeur"], B.prix_grue(g, "nb_disponibles")["valeur"]',
     '    n, d = g.get("nb_grues_chez_loueur"), g.get("nb_disponibles")'),
    ("PG-12", "api_web/prix_grues_calcul.py", '"mo")}" aria-label', '"x")}" aria-label'),
    ("PG-13", "api_web/prix_grues_textes.py", '    return ([] if logique == "MA" else [COMMUN.format(**f)]) + bloc', "    return [COMMUN.format(**f)] + bloc"),
    ("PG-13", "api_web/prix_grues_textes.py", '"jpm": _nombre(jours_par_mois, JOURS_PAR_MOIS)', '"jpm": "20"'),
    ("PG-13", "api_web/prix_grues_textes.py", '"hn": _nombre(heures_normales, HEURES_NORMALES)', '"hn": "8"'),
    ("PG-14", "api_web/prix_grues_textes.py", '("Fondations (bientôt)",', '("Fondations",'),
    ("PG-14", "api_web/prix_grues_textes.py", "avec les montants (bientôt)", "avec les montants"),
    ("PG-15", "grues/prix/calcul.py", "        if not ecs:\n", "        if False:\n"),
    ("PG-16", "api_web/prix_grues_rapport.py", '    n = sum(1 for r in calculs if r["pret"])', "    n = len(calculs)"),
    ("PG-16", "api_web/prix_grues_rapport.py", '("Période", 140, "left")', '("Période", 120, "left")'),
    ("PG-16", "api_web/prix_grues_rapport.py", "ECART_ECUSSON = 8.0", "ECART_ECUSSON = 0.0"),
    ("PG-16", "api_web/prix_grues_rapport.py", "    pg.fr.down(19)\n", "    pg.fr.down(14)\n"),
    ("PG-17", "api_web/prix_grues_commun.py", '    if nd and "," in t:\n        t = C.saisie(x, nd, nd)\n', ""),
    ("PG-17", "api_web/prix_grues_rapport.py", '("Poste", 158, "left"), ("Qté", 60, "right")', '("Poste", 178, "left"), ("Qté", 40, "right")'),
    # (27/12/2026, réunion de l'étape 5 — la suite SUIT) l'infobulle d'une ligne de liste est dite en texte par l'ÉTABLI
    # (``commun.en_texte``, pour tous les modules) : c'est lui que la mutation abîme ; l'échappement propre aux grues est parti
    ("PG-18", "api_web/etabli_compact.py", "C.esc(C.en_texte(d).strip())", "C.esc(d.strip())"),
    ("PG-19", "api_web/prix_grues.py", "    if auto:\n        x = C.lire_auto(v)", "    if True:\n        x = C.lire_auto(v)"),
    ("PG-19", "api_web/prix_grues.py", '        if x is not None and x != int(x):\n            raise ValueError("un nombre entier de butées")',
     "        if False:\n            pass"),
    ("PG-19", "api_web/prix_grues.py", '        if ch[1] == "nombre" and x is not None and x != int(x):', "        if False:"),
    ("PG-19", "api_web/prix_grues_base.py", "        if len(ch) == 4 and not ch[3].isdigit():", "        if False:"),
    ("PG-20", "grues/prix/base.py", "            if not isinstance(v, str) or not v.strip():", "            if False:"),
    ("PG-20", "grues/prix/base.py", "            if v in vus:", "            if False:"),
    ("PG-20", "grues/prix/base.py", "        if v is not None and not V.est_nombre(v):", "        if False:"),
    ("PG-24", "api_web/prix_grues_echange.py", 'FL.annee_par_defaut(auj, B.reglages(base).get("mois_rappel") if base else 11)', "FL.annee_par_defaut(auj)"),
    ("PG-27", "grues/prix/xlsx.py", "    if len(infos) > PARTIES_MAX or sum(i.file_size for i in infos) > DECOMPRESSE_MAX:", "    if False:"),
    # (lot DH, étape 4, P11 — K5.3d/K4.9) chaque correction de l'écriture des nombres retirée
    ("K5.3d", "api_web/prix_grues_commun.py", 'return "—" if x is None else C.saisie(x, 0, nd_max)',
     'return "—" if x is None else f"{x:.{nd_max}f}".rstrip("0").rstrip(".").replace(".", ",")'),
    ("K5.3d", "grues/prix/calcul.py", 'return "—" if x is None else EC.saisie(x, 0, nd)',
     'return "—" if x is None else f"{x:,.{nd}f}".replace(",", " ").replace(".", ",").rstrip("0").rstrip(",")'),
    ("K5.3d", "grues/prix/calcul.py", "    return SAISIE if abs(1000.0 * v - math.floor(1000.0 * v + 0.5)) <= SUR_LE_MILLIEME else nd\n",
     "    return nd\n"),
    ("K5.3d", "grues/prix/calcul.py", "        return AF.f_ecart(h, limite)\n", "        return _fr(h, SAISIE)\n"),
    ("K5.3d", "grues/prix/calcul.py", '"texte": f"HSC {_hsc(h, vmin)} m', '"texte": f"HSC {_fr(h)} m'),
    ("K5.3d", "api_web/prix_grues_textes.py", "    return PC.nombre(v, PC.SAISIE)\n", '    return f"{v:g}".replace(".", ",")\n'),
    ("K5.3d", "api_web/prix_grues_commun.py", '    return f"{nombre(x, SAISIE)}{C.NBSP}€"', '    return f"{nombre(x, 3 if abs(x) < 1 else 2)}{C.NBSP}€"'),
    ("K5.3d", "grues/prix/dossiers.py", "int(AF.fixe(100.0 * cpt[E.A_JOUR] / connus, 0))", "round(100.0 * cpt[E.A_JOUR] / connus)"),
    ("K5.3d", "grues/prix/lecture_loueur.py", "float(AF.fixe(100 * (apres - avant) / avant, 1))", "round(100 * (apres - avant) / avant, 1)"),
]


def muter(fichier, nouveau, ancien, section):
    """La section ``section`` jouée sur une copie du code où la correction est retirée : (texte trouvé une fois, code)."""
    with tempfile.TemporaryDirectory() as tmp:
        for nom in os.listdir(RACINE):
            if nom in (".git", ".temoin_tests", "__pycache__", "node_modules", "grues", "api_web"):
                continue
            os.symlink(os.path.join(RACINE, nom), os.path.join(tmp, nom))
        for d in ("grues", "api_web"):
            shutil.copytree(os.path.join(RACINE, d), os.path.join(tmp, d), ignore=shutil.ignore_patterns("__pycache__"))
        cible = os.path.join(tmp, fichier)
        src = open(cible, encoding="utf-8").read()
        if src.count(nouveau) != 1:
            return False, None
        open(cible, "w", encoding="utf-8").write(src.replace(nouveau, ancien))
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--rapide", "--section", section, "--racine", tmp],
                           capture_output=True, text=True, cwd=RACINE)
        return True, p.returncode


def main():
    t0 = time.time()
    for k, f in SECTIONS.items():
        if SECTION is None or SECTION == k:
            f()
    print(f"   (contrôles : {time.time() - t0:.1f} s)")
    if not RAPIDE:
        print("== mutations (chaque correction retirée : sa section rougit)")
        for ident, fichier, nouveau, ancien in MUTATIONS:
            trouve, code = muter(fichier, nouveau, ancien, ident)
            chk(f"mutation {ident} ({fichier}) : la correction retirée, la section rougit", trouve and code == 1,
                "texte absent ou répété" if not trouve else f"code {code} : AUCUN contrôle ne rougit")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom[:160], "|", str(info)[:300])
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
