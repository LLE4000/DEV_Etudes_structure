# -*- coding: utf-8 -*-
"""Charges sur plancher : la PARITÉ du site « Stab Méthodes » (api_web/plancher.py + plancher/charges/operations.py)
avec l'écran Streamlit modules/charges_plancher.py, qui reste la référence et le secours. Chaque contrôle rougit si
l'on retire ce qu'il protège.

L'écran Streamlit est EXÉCUTÉ, sans navigateur, avec un faux module d'écran (FauxSt) qui ENREGISTRE ce qu'il afficherait
et rend aux widgets la valeur que l'utilisateur y aurait laissée ; un espion sur le moteur relève ce que l'écran calcule.

  1. Le calcul (plus de 120 notes tirées au hasard, graine fixe, plus des cas choisis) : la fonction ``show()`` de
     l'écran est exécutée ; le résultat de ``verification.verifier`` qu'elle obtient est comparé, AU BIT PRÈS (texte JSON
     identique, flottants compris), à celui que le site calcule (api_web.plancher._calculer) ; un refus, une exception
     de l'écran (l'écran s'arrête) et l'erreur que le site montre sont comparés aussi.
  2. Ce que l'écran COMPOSE : la ligne de résumé de l'étape Plancher, le total de l'étape Charges, les barres de la
     carte Résultat, le compte des lignes non vérifiées, le tableau « Appuis de E1 » (charges au bit près, répartiteur,
     élément, taux), le balayage (enveloppe au bit près et sa phrase), la proposition de filière (au bit près), son
     texte, « Appliquer la proposition ».
  3. Les FORMULAIRES : « Parts annexe C » (lecture identique, exceptions comprises), « Nouvel élément de
     répartition », « Nouvelle fiche d'engin » — la fiche que l'écran ajoute est celle d'operations.py.
  4. Les DÉFAUTS de l'écran Streamlit, reproduits par le moteur et refusés ou signalés par le site (une saisie que
     l'écran ramène en silence à une valeur fausse est refusée, les plantages sont rendus lisibles).
  5. MUTATIONS : des copies altérées d'operations.py (un seuil, un arrondi, une table, un ordre) font rougir la parité.

    /usr/bin/python3.12 tests/test_charges_plancher_parite.py      (streamlit et pandas requis : c'est l'écran d'origine)
"""
import contextlib
import copy
import importlib.util
import json
import logging
import math
import os
import random
import re
import sys
import types

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from plancher.charges import bibliotheque as BIB  # noqa: E402
from plancher.charges import diffusion as DF  # noqa: E402
from plancher.charges import etat as ET  # noqa: E402
from plancher.charges import operations as OP  # noqa: E402
from plancher.charges import verification as V  # noqa: E402

from api_web import plancher as W  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:700]}]" if info and not cond else ""))


def js(x) -> str:
    """Le texte JSON d'un résultat : deux résultats égaux au bit près ont le même texte (repr des flottants)."""
    return json.dumps(x, sort_keys=True, ensure_ascii=False, default=str)


# ------------------------------------------------------------------ l'écran d'origine, sans navigateur
logging.disable(logging.WARNING)
sys.modules["acier.composants.svg_cliquable"] = types.SimpleNamespace(svg_cliquable=lambda *a, **k: None)
import modules.charges_plancher as CP  # noqa: E402
import modules.liaison as LI  # noqa: E402


class Relance(Exception):
    """st.rerun() : l'écran demande une nouvelle exécution."""


class Session(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


class FauxSt:
    """Un « st » qui ENREGISTRE ce que l'écran afficherait. Un widget rend la valeur de session de sa clé si elle
    existe, sinon sa valeur par défaut (comme Streamlit) ; ``libelles`` force la valeur d'un widget sans clé (formulaires) ;
    ``boutons`` : les clés (ou libellés) des boutons « cliqués » pendant cette exécution."""

    def __init__(self, session=None, boutons=(), libelles=None):
        self.session_state = session if session is not None else Session()
        self.boutons = set(boutons)
        self.libelles = dict(libelles or {})
        self.ev = []
        self.rappels = {}

    # affichage
    def _txt(self, sorte):
        def f(body="", *a, **k):
            self.ev.append((sorte, str(body)))
        return f

    def __getattr__(self, nom):
        if nom in ("markdown", "caption", "info", "warning", "error", "toast", "write"):
            return self._txt(nom)
        raise AttributeError(nom)

    def container(self, *a, **k):
        return contextlib.nullcontext()

    expander = form = container

    def columns(self, spec, **_):
        return [contextlib.nullcontext() for _ in range(spec if isinstance(spec, int) else len(spec))]

    def tabs(self, noms):
        return [contextlib.nullcontext() for _ in noms]

    def rerun(self):
        raise Relance()

    # widgets
    def _valeur(self, label, key, defaut):
        if label in self.libelles:
            return self.libelles[label]
        if key is not None and key in self.session_state:
            return self.session_state[key]
        if key is not None:
            self.session_state[key] = defaut
        return defaut

    def _rappel(self, key, on_change):
        if key is not None and on_change is not None:
            self.rappels[key] = on_change

    def number_input(self, label, value=0.0, *a, key=None, on_change=None, args=(), **k):
        self._rappel(key, (on_change, args))
        return self._valeur(label, key, value)

    def text_input(self, label, value="", *a, key=None, on_change=None, args=(), **k):
        self._rappel(key, (on_change, args))
        return self._valeur(label, key, value)

    def checkbox(self, label, value=False, *a, key=None, on_change=None, args=(), **k):
        self._rappel(key, (on_change, args))
        return self._valeur(label, key, value)

    def selectbox(self, label, options, index=0, *a, key=None, on_change=None, args=(), **k):
        self._rappel(key, (on_change, args))
        return self._valeur(label, key, list(options)[index] if options else None)

    def segmented_control(self, label, options, *a, default=None, key=None, on_change=None, args=(), **k):
        self._rappel(key, (on_change, args))
        return self._valeur(label, key, default)

    def multiselect(self, label, options, default=None, *a, key=None, **k):
        return self._valeur(label, key, list(default or []))

    def data_editor(self, df, *a, key=None, **k):
        return self.libelles.get("__appuis__", df)

    def file_uploader(self, *a, **k):
        return None

    def button(self, label, *a, key=None, **k):
        return key in self.boutons or label in self.boutons

    form_submit_button = button

    def download_button(self, *a, **k):
        return False


def installer(faux: FauxSt):
    CP.st = faux
    LI.st = faux


@contextlib.contextmanager
def espions():
    """Relève chaque appel de verification.verifier et de verification.balayer fait par l'écran."""
    vus = {"verifier": [], "balayer": []}
    v0, b0 = V.verifier, V.balayer

    def verifier(*a, **k):
        r = v0(*a, **k)
        vus["verifier"].append(r)
        return r

    def balayer(*a, **k):
        r = b0(*a, **k)
        vus["balayer"].append(r)
        return r
    V.verifier, V.balayer = verifier, balayer
    try:
        yield vus
    finally:
        V.verifier, V.balayer = v0, b0


def ecran(etat, vue="Plan", boutons=(), session=None):
    """L'écran d'origine sur ``etat`` : (ce qu'il a affiché, ce que le moteur lui a rendu, l'exception qui l'arrête)."""
    s = session if session is not None else Session()
    s["chp"] = copy.deepcopy(etat)
    s[CP.P + "vue"] = vue
    f = FauxSt(s, boutons)
    installer(f)
    exc = None
    with espions() as vus:
        try:
            CP.show()
        except Relance:
            pass
        except Exception as e:  # noqa: BLE001 — l'écran d'origine s'arrête : on le relève
            exc = e
    return f, vus, exc, s


def textes(f, sorte=None):
    return [b for k, b in f.ev if sorte is None or k == sorte]


# ------------------------------------------------------------------ les notes : tirées au hasard, graine fixe
ENGINS = list(ET.gabarits(ET.nouvel_etat()))
PLATEAUX = [n for n, d in ET.repartiteurs_disponibles(ET.nouvel_etat()).items() if d.get("type") == "plateau"]
PROFILS = list(BIB.profils())


def note_au_hasard(rng: random.Random):
    e = ET.nouvel_etat()
    cas = ET.cas_actif(e)
    pl = cas["plancher"]
    pl["type"] = rng.choice(["hourdis"] * 5 + ["dalle"] * 3 + ["predalle"] * 2)
    pl["L"] = round(rng.uniform(3.0, 9.0), 2)
    pl["sens"] = rng.choice([1, 1, 2])
    pl["q_presentes"] = rng.choice([0.0, 1.0, 2.5])
    h = pl["hourdis"]
    h.update({"M_Rd": round(rng.uniform(40, 220), 1), "V_Rd": round(rng.uniform(30, 160), 1), "nature": rng.choice(["Rd", "Rd", "service"]),
              "n_elements": rng.randint(3, 10), "b_element": rng.choice([0.6, 1.2, 1.2]), "etat": rng.choice(["poses", "clavetes", "chapes"]),
              "I": rng.choice([None, None, 0.00045]), "M_cr": rng.choice([None, 50.0]), "p_loc_adm": rng.choice([None, None, 1.2, 3.0]),
              "parts_annexe_C": rng.choice([None, None, {"0": 0.5, "1": 0.25}, {"0": 0.6, "1": 0.15, "2": 0.05}])})
    if rng.random() < 0.35:
        h["chape"].update({"oui": True, "epaisseur": rng.choice([0.04, 0.05, 0.06]), "fck_t": rng.choice([15.0, 25.0, 30.0]),
                           "collaborante": rng.random() < 0.7, "fck_exigee": rng.choice([None, 25.0])})
        if rng.random() < 0.6:
            h["M_Rd_chape"], h["V_Rd_chape"] = round(h["M_Rd"] * 1.4, 1), round(h["V_Rd"] * 1.2, 1)
    for t in ("dalle", "predalle"):
        d = pl[t]
        hh = rng.choice([0.16, 0.20, 0.24, 0.26])
        d.update({"h": hh, "d": round(hh - 0.03, 3), "As_inf": rng.choice([335.0, 524.0, 785.0, 1131.0]), "fyk": rng.choice([500.0, 500.0, 400.0]),
                  "beton": rng.choice(["C25/30", "C30/37", "C35/45"]), "fck_t": rng.choice([None, None, 22.0]),
                  "largeur": round(rng.uniform(3.0, 10.0), 1), "h1": rng.choice([0.0, 0.0, 0.05]), "armature_transversale_ok": rng.random() < 0.8})
    pl["predalle"].update({"b_predalle": rng.choice([1.2, 2.4]), "joints_armes": rng.random() < 0.6, "chape_durcie": rng.random() < 0.85,
                           "portee_etayee": rng.choice([None, None, round(pl["L"] / 2, 2)])})
    pr = cas["params"]
    pr.update({"gamma_G": rng.choice([1.35, 1.35, 1.0]), "gamma_Q": rng.choice([1.5, 1.5, 1.0]), "part_tranchant_element": rng.choice([1.0, 1.0, 0.7]),
               "k_flexion_heft240": rng.choice([None, None, 0.5]), "alpha_cc": rng.choice([1.0, 0.85])})
    if rng.random() < 0.3:
        pr.update({"joint_adm_kN_m": 15.0, "joint_longueur_m": 1.0})
    plancher = ET.construire(e, cas)[0]
    for _ in range(rng.choice([0, 1, 1, 1, 2])):
        ref = ET.ajouter_engin(e, cas, rng.choice(ENGINS), x=round(rng.uniform(0.4, plancher.L - 0.4), 2), y=round(rng.uniform(0.4, plancher.B - 0.4), 2))
        c = next(x for x in cas["charges"] if x["ref"] == ref)
        c["angle"] = rng.choice([0, 0, 90, 180, 270])
        c["P"] = {k: (0.0 if rng.random() < 0.04 else round(rng.uniform(5, 70), 1)) for k in c["P"]}
    for _ in range(rng.choice([0, 0, 1, 2])):
        ref = ET.ajouter_charge(e, cas, "ponctuel")
        c = cas["charges"][-1]
        c.update({"x": round(rng.uniform(0.2, plancher.L - 0.2), 2), "y": round(rng.uniform(0.2, plancher.B - 0.2), 2), "P": round(rng.uniform(5, 60), 1)})
    if rng.random() < 0.3:
        ET.ajouter_charge(e, cas, "lineaire")
        cas["charges"][-1].update({"orientation": rng.choice(["x", "y"]), "p": rng.choice([5.0, 10.0]), "longueur": rng.choice([1.2, 2.4])})
    if rng.random() < 0.3:
        ET.ajouter_charge(e, cas, "surfacique")
    refs = list(ET.construire(e, cas)[4]["empreintes"])
    for r in refs:
        u = rng.random()
        if u < 0.35:
            cas["repartiteurs"][r] = {"type": "plateau", "nom": rng.choice(PLATEAUX[:3] + PLATEAUX), "dx": rng.choice([0.0, 0.0, 0.1]), "dy": 0.0}
        elif u < 0.45 and r not in cas["repartiteurs"]:
            ET.regler_repartiteur(e, cas, r, "type", "filiere")
            if cas.get("filieres") and rng.random() < 0.5:
                cas["filieres"][-1]["nom"] = rng.choice(PROFILS)
    if refs:
        cas["selection"] = "rep:" + rng.choice(refs)
    return e


def notes_choisies():
    """Des cas nommés : les exemples du site, les défauts de l'écran, les bornes."""
    # d'abord des notes non conformes dont la proposition de filière aboutit (elles nourrissent aussi les mutations)
    out = []
    for nom, P in (("proposition trouvée (étançon de 120 kN sans filière)", "120"), ("proposition trouvée (étançon de 90 kN)", "90")):
        e = W.exemple("hourdis")
        W._faire(e, (["appuis", 4, "repartiteur"], "aucun"), (["filieres", 0, "-"], "1"), (["charges", 1, "P"], P))
        out.append((nom, e))
    e = W.exemple("hourdis")
    W._faire(e, (["appuis", 4, "repartiteur"], "aucun"), (["filieres", 0, "-"], "1"), (["charges", 1, "P"], "120"),
             (["proposition", "+"], "1"), (["proposition", "appliquer"], "1"), (["appuis", 1, "repartiteur"], "aucun"), (["charges", 0, "P", 1], "70"))
    out.append(("seconde proposition (filière F1p0 déjà appliquée)", e))
    out += [("exemple hourdis", W.exemple("hourdis")), ("exemple dalle", W.exemple("dalle")), ("exemple prédalle", W.exemple("predalle")),
            ("note neuve", W.nouvel_etat())]
    e = W.exemple("hourdis")
    e["fiches"]["repartiteurs"].append(OP.fiche_repartiteur("plateau", "Madrier azobé 600 × 200", "Azobé", 18.0, 12000.0, 9.0, "", 600.0, 200.0, 80.0,
                                                            OP.RECTANGLE))
    ET.cas_actif(e)["repartiteurs"]["E1.P1"] = {"type": "plateau", "nom": "Madrier azobé 600 × 200", "dx": 0.0, "dy": 0.0}
    out.append(("madrier 600 × 200 sous un pied 300 × 300 (l'écran s'arrête)", e))
    e = W.exemple("hourdis")
    ET.cas_actif(e)["charges"][0]["x"] = 7.0
    out.append(("engin hors du plancher (refus)", e))
    e = W.exemple("hourdis")
    ET.cas_actif(e)["plancher"]["hourdis"]["parts_annexe_C"] = {"0": 0.0}
    out.append(("parts annexe C « 0:0,5 » lues {0: 0} par l'écran (division par zéro)", e))
    e = W.exemple("hourdis")
    ET.cas_actif(e)["plancher"]["hourdis"]["nature"] = "service"
    out.append(("valeurs admissibles de service", e))
    e = W.exemple("hourdis")
    cas = ET.cas_actif(e)
    ref = ET.ajouter_engin(e, cas, "Étançon · semelle 150 × 150", x=2.0, y=2.4)   # son appui unique tombe sur le joint H2 | H3
    next(c for c in cas["charges"] if c["ref"] == ref)["P"] = {a["nom"]: 30.0 for a in ET.gabarits(e)["Étançon · semelle 150 × 150"]["appuis"]}
    out.append(("appui d'engin exactement sur un joint entre éléments", e))
    return out


rng = random.Random(20261107)
CAS = notes_choisies() + [(f"hasard n° {i + 1}", note_au_hasard(rng)) for i in range(120)]


# ------------------------------------------------------------------ l'écriture des nombres : un écart nommé
# ÉCART NOMMÉ (lot DH, étape 4, reliquats 15, 16 et 38 ; décision du bureau du 19/12/2026, docs/plancher/CHARGES_PLANCHER.md
# § 12) : le site écrit ses nombres par l'écrivain partagé (``operations.fmt`` = ``ecriture.resultat`` : les milliers à
# l'espace fine, le signe « − », un demi arrondi vers l'extérieur, un zéro sans signe) et une dimension d'un tenant
# (insécables autour de « × » et devant son unité) ; l'écran d'origine, qui n'est pas modifié, écrit par ``_fmt``
# (espace ordinaire, trait d'union, demi au pair, « -0,00 ») et à l'espace ordinaire. L'écran est donc REJOUÉ avec
# l'écrivain du site à la place de ``_fmt``, et un texte du site se compare au sien, ses insécables ramenées à l'espace
# ordinaire : ces deux substitutions, et elles seules — tout autre écart (gabarit, valeur, composition) rougit comme avant.
A_L_ECRAN = str.maketrans({"\u00a0": " ", "\u202f": " ", "\u2212": "-"})
FMT_ECRAN = CP._fmt                     # l'écrivain de l'écran d'origine, gardé pour le témoin de l'écart


def a_l_ecran(s: str) -> str:
    """Le texte du site écrit avec les blancs et le tiret de l'écran d'origine (l'écart nommé ci-dessus, rien d'autre)."""
    return s.translate(A_L_ECRAN)


def prop_a_l_ecran(p: dict) -> dict:
    """Une proposition du site, son texte écrit avec les blancs de l'écran d'origine (l'écart nommé)."""
    return {**p, "texte": a_l_ecran(p["texte"])} if "texte" in p else p


def fmt_du_site(x, nd=2) -> str:
    """L'écrivain du site, mis à la place de ``_fmt`` dans l'écran rejoué (blancs et tiret de l'écran)."""
    return a_l_ecran(OP.fmt(x, nd))


_h = ET.cas_actif(W.exemple("hourdis"))
# (26/12/2026, réunion de l'étape 5 — la parité a TROUVÉ : l'étape 5 (E3b, S3 point 7) fait garder ses chiffres utiles à une petite
#  valeur CALCULÉE — « 7,2 » où zéro décimale la réduisait à « 7 », « 0,0432 » où une décimale écrivait « 0,0 »
#  (``acier.ecriture.decimales_utiles``, au seuil de deux chiffres) — sans avoir nommé l'écart avec l'écran d'origine. Il l'est ici,
#  avec ses témoins ; partout où les décimales demandées laissent deux chiffres utiles, les deux écrivains restent égaux)
chk("écart nommé, ce qu'il couvre et rien de plus : « n × b m » d'un tenant au site, à l'espace ordinaire à l'écran ; "
    "« −1 234,50 » / « -1 234,50 » ; un demi vers l'extérieur (172,5 → « 173 ») / au pair (« 172 ») ; « 0,00 » / « -0,00 » ; "
    "une petite valeur calculée garde ses chiffres utiles (« 7,2 » / « 7 », « 0,0432 » / « 0,0 »)",
    "\u00a0×\u00a0" in OP.resume_plancher(_h) and "\u00a0m · " in OP.resume_plancher(_h)
    and a_l_ecran(OP.resume_plancher(_h)) == CP._resume_plancher(_h, None)
    and OP.fmt(-1234.5) == "\u22121\u202f234,50" and fmt_du_site(-1234.5) == FMT_ECRAN(-1234.5) == "-1 234,50"
    and (OP.fmt(172.5, 0), FMT_ECRAN(172.5, 0)) == ("173", "172") and (OP.fmt(-0.0), FMT_ECRAN(-0.0)) == ("0,00", "-0,00")
    and all(fmt_du_site(x, nd) == FMT_ECRAN(x, nd) for x in (0.0, 1.0, 7.2, 12.34, 1234.567, -3.25, 1e6) for nd in (0, 2)
            if nd == 2 or abs(x) >= 10 or float(x).is_integer())
    and (fmt_du_site(7.2, 0), FMT_ECRAN(7.2, 0)) == ("7,2", "7") and (fmt_du_site(-3.25, 0), FMT_ECRAN(-3.25, 0)) == ("-3,25", "-3")
    and (OP.fmt(0.0432, 1), FMT_ECRAN(0.0432, 1)) == ("0,0432", "0,0"),
    (OP.resume_plancher(_h), CP._resume_plancher(_h, None), OP.fmt(172.5, 0), OP.fmt(-0.0)))
CP._fmt = fmt_du_site


# ------------------------------------------------------------------ 1. le calcul, au bit près
print("\n=== 1. Le calcul : l'écran Streamlit exécuté, son moteur relevé, comparé au site au bit près ===")
stats = {"calc": 0, "refus": 0, "plante": 0, "nok": 0, "ok": 0, "hourdis": 0, "dalle": 0, "predalle": 0, "plateau": 0, "filiere": 0,
         "local": 0, "joint": 0, "fissuration": 0, "engins": 0}
ecarts = []
memo = {}
for nom, etat in CAS:
    f, vus, exc, _ = ecran(etat)
    cas = ET.cas_actif(copy.deepcopy(etat))
    site = W._calculer(etat, cas)
    memo[nom] = (f, vus, exc, site)
    stats[cas["plancher"]["type"]] += 1
    stats["engins"] += sum(1 for c in cas["charges"] if c["type"] == "engin")
    if exc is not None:
        stats["plante"] += 1
        # (24/12/2026, recalcul 19 — le contrôle SUIT : une valeur que la saisie refuse, venue d'un fichier, se dit AVANT tout calcul)
        if "res" in site or not (site.get("a_corriger") or str(exc) in site.get("erreur", "")):
            ecarts.append((nom, "l'écran s'arrête", repr(exc), site.get("erreur")))
        continue
    if not vus["verifier"]:
        # l'écran s'est arrêté sur « Donnée manquante » (construction impossible)
        if "res" in site:
            ecarts.append((nom, "l'écran n'a rien calculé", textes(f, "error")))
        continue
    r_ecran = vus["verifier"][0]
    if js(r_ecran) != js(site.get("res")):
        ecarts.append((nom, "résultats différents"))
        continue
    stats["calc"] += 1
    stats[r_ecran["statut"] if r_ecran["statut"] in ("refus", "nok") else "ok"] += 1
    for v in r_ecran["verifications"]:
        if v["famille"] in stats:
            stats[v["famille"]] += 1
chk(f"{len(CAS)} notes : le résultat du moteur dans l'écran Streamlit = celui du site, AU BIT PRÈS (texte JSON identique)", not ecarts, ecarts[:3])
chk(f"couverture : {stats}", stats["calc"] >= 80 and stats["refus"] >= 3 and stats["nok"] >= 10 and stats["ok"] >= 10 and stats["plante"] >= 1
    and min(stats["hourdis"], stats["dalle"], stats["predalle"]) >= 10 and min(stats["plateau"], stats["filiere"], stats["local"], stats["joint"]) >= 3,
    stats)
f, vus, exc, site = memo["madrier 600 × 200 sous un pied 300 × 300 (l'écran s'arrête)"]
chk("défaut de l'écran : un madrier plus étroit que le pied ARRÊTE l'écran Streamlit (ValueError non rattrapée) ; le site l'écrit",
    isinstance(exc, ValueError) and "Empreinte plus grande que le plateau" in site.get("erreur", ""), (exc, site.get("erreur")))
f, vus, exc, site = memo["parts annexe C « 0:0,5 » lues {0: 0} par l'écran (division par zéro)"]
chk("défaut de l'écran : des parts nulles ({0: 0}, ce que l'écran lit dans « 0:0,5 ») ARRÊTENT l'écran (division par zéro) ; le site l'écrit",
    # (24/12/2026, recalcul 19 — SUIT : avant « Calcul impossible : … », sur l'exception → après la valeur nommée, comme à la saisie)
    isinstance(exc, ZeroDivisionError) and "res" not in site and site.get("erreur", "").startswith("À corriger avant le calcul : Parts annexe C : "),
    (exc, site.get("erreur")))
e = W.nouvel_etat()
# (lot DH, K4.2 : le site lit « 0:0,5 » à la française — la part 0,5 —, là où l'écran lisait {0: 0} en silence ; un rang 0
#  seul à 0,5 reste refusé par le site, la somme des parts n'y fait pas 1)
chk("le site lit « 0:0,5 ; 1:0,25 » à la française ({0: 0,5 ; 1: 0,25} — l'écran lisait {0: 0} en silence) et refuse "
    "« 0:0,5 » seul (0,5 + 2 × 0 ≠ 1)",
    W.modifier(copy.deepcopy(e), ["plancher", "hourdis", "parts_annexe_C"], "0:0,5") is not None
    and W.modifier(e, ["plancher", "hourdis", "parts_annexe_C"], "0:0,5 ; 1:0,25") is None
    and ET.cas_actif(e)["plancher"]["hourdis"]["parts_annexe_C"] == {"0": 0.5, "1": 0.25})


# ------------------------------------------------------------------ 2. ce que l'écran compose
print("\n=== 2. Ce que l'écran compose : résumés, barres, tableau des appuis, balayage, proposition ===")
fmt0 = CP._fmt
mauvais = {"resume": [], "total": [], "barres": [], "nv": [], "appuis": [], "balayage": [], "texte_bal": []}
n_app = n_bal = 0
RE_BARRE = re.compile(r'<div class="chp-row"><span>([^<]+)</span>.*?<span class="chp-v"[^>]*>(\d+) %</span>')
RE_APPUI = re.compile(r"<tr><td><b>([^<]+)</b></td><td class='n'>([^<]+) kN</td><td>([^<]*)</td><td>([^<]*)</td><td class='n[^']*'>([^<]+)</td></tr>")


def repr_fmt(x, nd=2):
    return repr(float(x))


# ÉCART NOMMÉ (24/12/2026, constats 04 et 05 du recalcul ; docs/plancher/CHARGES_PLANCHER.md § 14) : la phrase des positions
# admissibles. L'écran d'origine, qui n'est pas modifié, écrit le minimum et le maximum des positions d'un seul tenant — le milieu de la
# portée, où l'engin ne passe pas, y est dit admissible — et « Aucune position admissible le long de la portée… » sans dire qu'un
# répartiteur est exigé partout ; le site écrit chaque zone et le dit. Une seule zone, ou aucune pour une autre raison : le même texte.
def phrase_d_avant(b) -> str:
    xa = b["x_admissibles"]
    if not xa:
        return "Aucune position admissible le long de la portée avec les charges et répartiteurs actuels."
    return (f"Positions admissibles du centre de l'engin : de {fmt0(min(xa))} à {fmt0(max(xa))} m par pas de 10 cm "
            f"({len(xa)} positions sur {len(b['points'])}).")


def phrase_paritaire(b, legendes) -> bool:
    """L'écran écrit sa phrase (min et max) ; celle du site est la même, sauf dans les cas de l'écart nommé — et, avec des positions « à
    vérifier » (réunion des deux parts du second audit, 24/12/2026), le site les nomme en plus : sans ce qu'il en dit, le même texte ; s'il n'y
    a qu'elles, sa phrase commence par elles, et celle de l'écran dit « aucune »."""
    if not b["zones"] and b["zones_a_verifier"]:
        return phrase_d_avant(b) in legendes and OP.legende_balayage(b).startswith("Positions à vérifier du centre de l'engin : ")
    ecart = len(b["zones"]) > 1 or (not b["zones"] and b["repartiteur_exige"]) or any(x0 == x1 for x0, x1 in b["zones"])
    phrase, _, reserve = a_l_ecran(OP.legende_balayage(b)).partition(" ; à vérifier : ")
    phrase += "." if reserve else ""
    return phrase_d_avant(b) in legendes and (phrase == phrase_d_avant(b)) != ecart and bool(reserve) == bool(b["zones_a_verifier"])


# ÉCART NOMMÉ (24/12/2026, constat 14) : le tableau « Appuis de E1 ». L'écran d'origine cherche l'élément d'un pied par y0 ≤ y < y1 :
# un pied posé sur le bord y = B du plancher n'y a ni élément ni taux (« — », « — »). Le site lit le dernier élément, qui le porte
# (plancher.element_de), comme il le faisait déjà d'un étançon. Tout le reste du tableau : au bit près.
def appuis_d_avant(lignes, plancher, index):
    y = {e.ref: e.y for e in index["empreintes"].values()}
    lignes = [dict(li, element=None, taux=None) if y[li["ref"]] >= plancher.elements()[-1].y1 else li for li in lignes]
    return [(li["appui"], repr(float(li["charge"])), li["repartiteur"], li["element"] or "—",
             f"{li['taux'] * 100:.0f} %" if li["taux"] is not None else "—") for li in lignes]


def tableau_appuis(etat, ref):
    """Le tableau « Appuis de <ref> » que l'écran d'origine compose, l'engin sélectionné et son format remplacé par repr."""
    e2 = copy.deepcopy(etat)
    ET.cas_actif(e2)["selection"] = f"engin:{ref}"
    CP._fmt = repr_fmt
    try:
        f2 = ecran(e2)[0]
    finally:
        CP._fmt = fmt0
    return RE_APPUI.findall(next((b for b in textes(f2, "markdown") if "<th>Appui</th>" in b), ""))


for nom, etat in CAS:
    f, vus, exc, site = memo[nom]
    if exc is not None or not vus["verifier"]:
        continue
    cas = ET.cas_actif(copy.deepcopy(etat))
    res = vus["verifier"][0]
    plancher, _, _, _, index = ET.construire(etat, cas)
    # résumé de l'étape Plancher et total de l'étape Charges, en texte ET au bit près (format remplacé par repr)
    cap = textes(f, "caption")
    if a_l_ecran(OP.resume_plancher(cas)) not in cap:
        mauvais["resume"].append(nom)
    if f"{len(cas['charges'])} objet(s) · {a_l_ecran(OP.fmt(OP.total_charges(cas), 0))} kN au total" not in cap:
        mauvais["total"].append(nom)
    # les barres de la carte Résultat et le compte des lignes non vérifiées
    carte = next((b for b in textes(f, "markdown") if '<div class="chp-res">' in b), "")
    barres = [(lab, int(p)) for lab, p in RE_BARRE.findall(carte)]
    if barres != [(lab, int(f"{t * 100:.0f}")) for _, lab, t in OP.barres(res)]:
        mauvais["barres"].append((nom, barres, OP.barres(res)))
    nv = OP.non_verifies(res)
    if bool(nv) != ("ligne(s) non vérifiée(s)" in carte) or (nv and f"{len(nv)} ligne(s)" not in carte):
        mauvais["nv"].append(nom)
    # le tableau « Appuis de E1 » : l'écran, son format remplacé par repr (au bit près)
    for c in [c for c in cas["charges"] if c["type"] == "engin"][:1]:
        lu = tableau_appuis(etat, c["ref"])
        attendu = appuis_d_avant(OP.appuis_engin(cas, res, plancher, index, c["ref"]), plancher, index)
        n_app += 1
        if lu != attendu:
            mauvais["appuis"].append((nom, lu[:2], attendu[:2]))
    # le balayage : l'enveloppe au bit près, la phrase des positions admissibles
    engins = [c["ref"] for c in cas["charges"] if c["type"] == "engin"]
    if engins and res["statut"] != "refus" and n_bal < 15:
        f3, vus3, exc3, _ = ecran(etat, vue="Balayage")
        if exc3 is None and vus3["balayer"]:
            n_bal += 1
            b = OP.balayage(etat, cas, res, engins[0])
            if js(b["balayage"]) != js(vus3["balayer"][0]):
                mauvais["balayage"].append(nom)
            if not phrase_paritaire(b["balayage"], textes(f3, "caption")):
                mauvais["texte_bal"].append(nom)
for k, lst in mauvais.items():
    chk(f"composé par l'écran = operations.py : {k} ({len(lst)} écart(s))", not lst, lst[:2])
chk(f"le tableau des appuis a été comparé sur {n_app} notes, le balayage sur {n_bal}", n_app >= 30 and n_bal >= 10, (n_app, n_bal))
# l'écart nommé de la phrase, sur ses deux états : l'écran et le site exécutés
ecart_bal = {}
for nom, gab, P, typ, plaque in (("deux zones", "Étançon · semelle 150 × 150", "25", "SP 200-4X", "plateau:Tôle acier S235 · 600 × 600 × 20"),
                                 ("répartiteur exigé partout", "Nacelle ciseaux · gabarit", "8", "SP 320-11", "aucun")):
    e = W._faire(W.nouvel_etat(), (["plancher", "hourdis", "type_cat"], typ + " · Ergon 2018"), (["charges", "+engin"], gab))
    W._faire(e, *[(["charges", 0, "P", j], P) for j in range(len(ET.gabarits(e)[gab]["appuis"]))], (["appuis", 0, "repartiteur"], plaque))
    cas = ET.cas_actif(e)
    f3, vus3, exc3, _ = ecran(e, vue="Balayage")
    b = OP.balayage(e, cas, W._calculer(e, cas)["res"], "E1")["balayage"]
    ecart_bal[nom] = (exc3 is None and js(b) == js(vus3["balayer"][0]) and phrase_paritaire(b, textes(f3, "caption")), phrase_d_avant(b), OP.legende_balayage(b))
chk("écart nommé, la phrase du balayage : « de 0,00 à 7,20 m » à l'écran d'origine, « de 0,00 à 1,00 m et de 6,20 à 7,20 m » au site ; "
    "« répartiteur exigé » au site seulement",
    all(x[0] for x in ecart_bal.values()) and "de 0,00 à 7,20 m par" in ecart_bal["deux zones"][1] and "de 0,00 à 1,00 m et de 6,20 à 7,20 m"
    in ecart_bal["deux zones"][2] and "répartiteur exigé" in ecart_bal["répartiteur exigé partout"][2], ecart_bal)
# l'écart nommé du tableau des appuis : P1 et P2 à 45 kN sur le bord y = 9,60 m (tôles 600 × 600 × 30)
e = W._faire(W.nouvel_etat(), (["plancher", "hourdis", "type_cat"], "SP 200-5-2X · Ergon 2018"),
             (["charges", "+engin"], next(g for g in ET.gabarits(W.nouvel_etat()) if "MRT 2150" in g)))
W._faire(e, *[(["charges", 0, "P", j], P) for j, P in enumerate(("45", "45", "5", "5"))], (["charges", 0, "x"], "3,6"), (["charges", 0, "y"], "7,08"),
         (["appuis", 0, "repartiteur"], "plateau:Tôle acier S235 · 600 × 600 × 30"), (["appuis", 0, "idem"], "1"))
cas = ET.cas_actif(e)
calc_ = W._calculer(e, cas)
lu, lignes = tableau_appuis(e, "E1"), OP.appuis_engin(cas, calc_["res"], calc_["plancher"], calc_["index"], "E1")
chk("écart nommé, le tableau des appuis : un pied sur le bord y = B, « — » sans taux à l'écran d'origine, H8 et son taux au site ; le reste au bit près",
    lu == appuis_d_avant(lignes, calc_["plancher"], calc_["index"]) and [x[3:] for x in lu[:2]] == [("—", "—")] * 2
    and [(li["element"], li["taux"]) for li in lignes[:2]] == [("H8", calc_["res"]["elements"][-1]["taux"])] * 2, (lu, lignes))


# ÉCART NOMMÉ (24/12/2026, constat 16) : « Proposer une filière ». L'écran d'origine pose une filière par appui en défaut, même deux au même
# endroit (deux roues d'un essieu) ; le site en pose une seule sous les appuis qu'elle rencontre. Il ne peut jouer que si deux appuis du cas
# ont la même abscisse (à la plus large semelle du catalogue près, 0,30 m) à moins de la plus longue filière essayée ; ailleurs, au bit près.
# Et une filière déjà posée garde sa place au site : ses essais (« recouvre ») et son texte la nomment, l'écran d'origine passe par-dessus.
def appuis_en_file(index, plancher) -> bool:
    es, L = list(index["empreintes"].values()), 5 * plancher.elements()[0].largeur
    return any(abs(a.x - b.x) < 0.30 and abs(a.y - b.y) < L for i, a in enumerate(es) for b in es[i + 1:])


def gene(prop) -> str:
    """Le mot du site que l'écran d'origine n'a pas : la filière déjà posée qui a écarté des candidats, quand rien n'est trouvé."""
    noms = dict.fromkeys(t["recouvre"] for t in prop.get("essais", []) if t.get("recouvre")) if not prop.get("trouve") else ()
    return f" sans recouvrir {' ou '.join(noms)}" if noms else ""


def recouvre(etat, cas, prop) -> bool:
    """La proposition, appliquée, met-elle deux pièces à la même place qui n'y étaient pas ?"""
    c2, e2 = copy.deepcopy(cas), copy.deepcopy(etat)
    avant = ET.avis_recouvrement(ET.construire(etat, cas)[4])
    if prop.get("trouve"):
        OP.appliquer_proposition(c2, prop)
    return ET.avis_recouvrement(ET.construire(e2, c2)[4]) not in (avant, [])


# la proposition de filière : l'écran (_proposer, le bouton « Proposer… ») contre operations.proposer_filiere
props, n_prop, n_trouve, n_file = [], 0, 0, 0
PROP_ECRAN = {}
for nom, etat in CAS:
    f, vus, exc, site = memo[nom]
    if exc is not None or not vus["verifier"] or vus["verifier"][0]["statut"] != "nok" or n_prop >= 16:
        continue
    cas = ET.cas_actif(copy.deepcopy(etat))
    res = vus["verifier"][0]
    plancher, _, _, _, index = ET.construire(etat, cas)
    s = Session()
    installer(FauxSt(s))
    try:
        CP._proposer(etat, copy.deepcopy(cas), res, plancher, index)
    except Exception as e:  # noqa: BLE001
        s[CP.P + "proposition"] = {"exception": repr(e)}
    try:
        p_site = OP.proposer_filiere(etat, copy.deepcopy(cas), res, plancher, index)
    except Exception as e:  # noqa: BLE001
        p_site = {"exception": repr(e)}
    n_prop += 1
    n_trouve += bool(p_site.get("trouve"))
    PROP_ECRAN[nom] = s[CP.P + "proposition"]
    if js(s[CP.P + "proposition"]) != js(prop_a_l_ecran(p_site)):
        if "exception" in p_site or not (appuis_en_file(index, plancher) or gene(p_site)) or recouvre(etat, cas, p_site):
            props.append(nom)
            continue
        n_file += 1                                       # (l'écart nommé : la proposition du site, sans deux pièces au même endroit)
        PROP_ECRAN[nom] = prop_a_l_ecran(p_site)
    if "exception" in p_site:
        continue
    # le texte affiché, puis « Appliquer la proposition »
    s2 = Session({CP.P + "proposition": p_site})
    f4 = FauxSt(s2, boutons={CP.P + "btn_appliquer"})
    installer(f4)
    c_ecran, c_site = copy.deepcopy(cas), copy.deepcopy(cas)
    try:
        CP._carte_resultat(etat, c_ecran, res, plancher, index)
    except Relance:
        pass
    vu = textes(f4, "info") + textes(f4, "warning")
    if OP.phrase_proposition(p_site).replace(gene(p_site), "") not in vu or gene(p_site) not in OP.phrase_proposition(p_site):
        props.append((nom, "texte", vu[:1]))
    if p_site["trouve"]:
        OP.appliquer_proposition(c_site, p_site)
        if js(c_ecran) != js(c_site):
            props.append((nom, "appliquer"))
chk(f"proposition de filière ({n_prop} notes non conformes, {n_trouve} trouvées) : écran = operations.py au bit près, même texte, même « Appliquer » "
    f"— sauf l'écart nommé des appuis en file, ou d'une filière déjà posée ({n_file} notes)", not props and n_prop >= 10 and n_trouve >= 2 and n_prop - n_file >= 8, (props[:3], n_prop, n_trouve, n_file))
# … l'écart nommé, sur son état : MT 1840, 4 × 80 kN en x 2,79, SPN 200-4-6x, L 6,5
e = W._faire(W.nouvel_etat(), (["plancher", "L"], "6,5"), (["plancher", "hourdis", "type_cat"], "SPN 200-4-6x · Ergon 2018"),
             (["charges", "+engin"], next(g for g in ET.gabarits(W.nouvel_etat()) if "MT 1840" in g and "déplacement" in g)))
W._faire(e, *[(["charges", 0, "P", j], "80") for j in range(4)], (["charges", 0, "x"], "2,79"))
cas = ET.cas_actif(e)
r_ = W._calculer(e, cas)
s = Session()
installer(FauxSt(s))
CP._proposer(e, copy.deepcopy(cas), r_["res"], r_["plancher"], r_["index"])
vieux, neuf = s[CP.P + "proposition"], OP.proposer_filiere(e, copy.deepcopy(cas), r_["res"], r_["plancher"], r_["index"])
chk("écart nommé, la proposition sous un essieu : à l'écran d'origine quatre filières, deux à deux au même endroit ; au site une par essieu, "
    "sous ses deux roues, entre 95 et 100 % (96 % ; 98 % quand le poids des filières compte)",
    len(vieux["filieres"]) == 4 and recouvre(e, cas, vieux) and not recouvre(e, cas, neuf)
    and [sorted(r for r, rp in neuf["repartiteurs"].items() if rp["id"] == f["id"]) for f in neuf["filieres"]] == [["E1.R1", "E1.R2"], ["E1.R3", "E1.R4"]]
    and 0.95 < neuf["taux_max"] <= 1.0, (vieux.get("texte"), neuf.get("texte"), neuf.get("taux_max")))
# … et sur une filière déjà posée : SP 265-8X, L 7,2, T1 (20 kN, y 4,2) sur une HEB 140 de 3,60 m (de 2,4 à 6,0), T2 (50 kN) en y 6,6
e = W._faire(W.nouvel_etat(), (["plancher", "L"], "7,2"), (["plancher", "hourdis", "type_cat"], "SP 265-8X · Ergon 2018"),
             *[(["charges", *c], v) for k, P_, y in ((0, "20", "4,2"), (1, "50", "6,6"))
               for c, v in ((("+",), "ponctuel"), ((k, "P"), P_), ((k, "x"), "3,6"), ((k, "y"), y))], (["appuis", 0, "repartiteur"], "filiere:nouvelle"))
cas = ET.cas_actif(e)
r_ = W._calculer(e, cas)
s = Session()
installer(FauxSt(s))
CP._proposer(e, copy.deepcopy(cas), r_["res"], r_["plancher"], r_["index"])
vieux, neuf = s[CP.P + "proposition"], OP.proposer_filiere(e, copy.deepcopy(cas), r_["res"], r_["plancher"], r_["index"])
chk("écart nommé, une filière déjà posée : à l'écran d'origine une seconde de 2,40 m par-dessus sur 0,60 m ; au site aucune, et le texte nomme celle qui "
    "tient la place",
    vieux["trouve"] and [(f["longueur"], f["y"]) for f in vieux["filieres"]] == [(2.4, 6.6)] and recouvre(e, cas, vieux) and not neuf["trouve"]
    and " sous 100 % sans recouvrir F1 · HEB 140 (" in OP.phrase_proposition(neuf), (vieux.get("texte"), OP.phrase_proposition(neuf)))


# ------------------------------------------------------------------ 3. les formulaires
print("\n=== 3. Les formulaires de l'écran : parts annexe C, nouvel élément, nouvelle fiche d'engin ===")
parts_ko = []
for s_ in ["0:0.5, 1:0.25", "0:0.5;1:0.25", "0:0,5", "", "  ", "0:0.5, 1", "a:b", "0:1:2", "2:0.1, 0:0.8", "0 : 0.6 ; 1 : 0.2", "0:-0.5", "1:0.5"]:
    cas = ET.nouveau_cas("C")
    sess = Session({CP.P + "w_parts_C": s_})
    fa = FauxSt(sess)
    installer(fa)
    CP._parts_annexe_c(cas)
    rappel, args = fa.rappels[CP.P + "w_parts_C"]
    try:
        rappel(*args)
        e_ecran = js(cas["plancher"]["hourdis"]["parts_annexe_C"])
    except Exception as e:  # noqa: BLE001
        e_ecran = type(e).__name__
    try:
        e_site = js(OP.lire_parts_annexe_c(s_))
    except Exception as e:  # noqa: BLE001
        e_site = type(e).__name__
    if e_ecran != e_site:
        parts_ko.append((s_, e_ecran, e_site))
# ÉCART NOMMÉ (lot DH, K4.2 ; décision du bureau du 16/12/2026, les nombres à la française) : le champ « Parts C.1 » du site
# s'écrit « 0:0,5 ; 1:0,25 » et se lit avec « , » ou « . » comme virgule décimale, « ; » entre deux couples ; l'ancienne
# écriture (« 0:0.5, 1:0.25 », celle de l'écran et des notes enregistrées avant) reste lue À L'IDENTIQUE. Deux saisies
# seulement se lisent autrement que l'écran : « 0:0,5 » (l'écran lisait {0: 0}, la virgule coupant le couple en silence ;
# le site lit 0,5) et « 0:0.5, 1 » (l'écran ignorait « 1 » en silence ; le site refuse le couple illisible).
ECARTS_PARTS = {"0:0,5": js({0: 0.5}), "0:0.5, 1": "ValueError"}        # (la saisie → ce que le site en lit)
chk("« Parts annexe C » : 12 saisies lues comme l'écran les lit (valeurs et exceptions), sauf les deux de l'écart nommé",
    {s_: site for s_, _ecran, site in parts_ko} == ECARTS_PARTS, parts_ko)
chk("« Parts annexe C » : l'écriture du site, relue, rend les mêmes parts (« 0:0,5 ; 1:0,25 » ; une part de six décimales "
    "gardée) ; l'ancienne écriture de l'écran se lit à l'identique",
    OP.texte_parts_annexe_c({0: 0.5, 1: 0.25}) == "0:0,5 ; 1:0,25"
    and all(OP.lire_parts_annexe_c(OP.texte_parts_annexe_c(d)) == d for d in ({0: 0.5, 1: 0.25}, {0: 0.6, 1: 0.15, 2: 0.05},
                                                                             {0: 0.333334, 1: 0.333333}))
    and OP.lire_parts_annexe_c(", ".join(f"{k}:{v}" for k, v in {0: 0.5, 1: 0.25}.items())) == {0: 0.5, 1: 0.25})

fiches_ko, fiches_site = [], []
FY_ECRAN = {"S235": 235.0, "S355": 355.0}      # la table de l'écran d'origine (modules/charges_plancher.py), sans épaisseur
for typ, nom, mat, fval, E, masse, src, A, B, t, prof in [
        ("plateau", "Plateau azobé 800", "Azobé", 18.0, 12000.0, 30.0, "fiche 2026", 800.0, 800.0, 80.0, OP.RECTANGLE),
        ("plateau", "Tôle S355", "S355", 0.0, 210000.0, 0.0, "", 600.0, 600.0, 25.0, OP.RECTANGLE),
        ("plateau", "OSB sans f", "OSB", 0.0, 4000.0, 8.0, "", 1250.0, 625.0, 18.0, OP.RECTANGLE),
        ("filiere", "Madrier C24 75×225", "Bois C24", 14.8, 11000.0, 8.0, "EN 338", 75.0, 225.0, 20.0, OP.RECTANGLE),
        ("filiere", "HEB 200 S355", "S355", 0.0, 210000.0, 61.3, "", 600.0, 600.0, 20.0, "HEB 200"),
        ("filiere", "  Espace  ", "S235", 0.0, 210000.0, 0.0, "", 100.0, 300.0, 20.0, OP.RECTANGLE)]:
    etat = ET.nouvel_etat()
    lib = {"Type": typ, "Nom": nom, "Matériau": mat, "f (MPa) : fy/γM0 ou f_m,d": fval, "E (MPa)": E, "Masse (kg ou kg/m)": masse,
           "Source (fiche, norme, date)": src, "Plateau A · ou filière : b (largeur)": A, "Plateau B · ou filière : h (hauteur sur champ)": B,
           "Plateau : épaisseur t": t, "Filière : profilé du catalogue (sinon rectangle b × h)": prof}
    installer(FauxSt(Session(), boutons={"Enregistrer l'élément"}, libelles=lib))
    try:
        CP._nouvel_element(etat)
    except Relance:
        pass
    attendu = OP.fiche_repartiteur(typ, nom, mat, fval, E, masse, src, A, B, t, prof)
    # ÉCART NOMMÉ (lot A, NBN EN 1993-1-1 ANB:2018 3.2.1(1), option a) : un acier sans f saisi prend à l'écran d'origine
    # f_y = 235 / 355 sans épaisseur (FY_ECRAN) ; le site, f_y de la nuance à l'épaisseur de l'élément (OP.fy_materiau :
    # plateau t, profilé max(t_f, t_w), rectangle la plus petite dimension). Tout le reste de la fiche : au bit près.
    attendu_ecran = dict(attendu, f=FY_ECRAN[mat]) if (not fval and mat in OP.ACIERS_MATERIAU) else attendu
    if js(etat["fiches"]["repartiteurs"]) != js([attendu_ecran]):
        fiches_ko.append((nom, etat["fiches"]["repartiteurs"], attendu_ecran))
    fiches_site.append((nom.strip(), attendu["f"]))
chk("« Nouvel élément de répartition » : la fiche ajoutée par l'écran = operations.fiche_repartiteur (6 fiches, au bit près, sauf l'écart nommé de f_y)",
    not fiches_ko, fiches_ko[:2])
chk("… l'écart nommé : f_y de la nuance à l'épaisseur — tôle S355 de 25 mm → 345 (tableau 3.3 ANB, 16 < t ≤ 40), HEB 200 S355 (t_f 15) → 355, "
    "rectangle S235 100 × 300 → 215 (sa plus petite dimension, 80 < t ≤ 100 mm), f saisi gardé",
    dict(fiches_site) == {"Plateau azobé 800": 18.0, "Tôle S355": 345.0, "OSB sans f": None, "Madrier C24 75×225": 14.8, "HEB 200 S355": 355.0, "Espace": 215.0},
    fiches_site)

import pandas as pd  # noqa: E402  (l'écran d'origine en a besoin pour son tableau d'appuis)
eng_ko = []
for nom, typ, lng, lrg, fl, appuis, src in [
        ("Grue X 12 t", "pieds", 5.5, 2.5, 4.0, [dict(a) for a in OP.APPUIS_FICHE_DEFAUT], "doc 2026 p. 4"),
        ("Nacelle Y", "roues", 2.5, 1.2, 0.0, [{"nom": "R1", "dx": 1.0, "dy": -0.5, "a": 0.2, "b": 0.25, "P": 22.5, "phi": 1.4},
                                             {"nom": "R2", "dx": -1.0, "dy": 0.5, "a": 0.2, "b": 0.25, "P": 18.0, "phi": 1.0}], ""),
        ("Chenillard", "chenilles", 4.0, 2.2, 1.5, [{"nom": "S1", "dx": 0.0, "dy": 0.0, "a": 0.4, "b": 0.4, "P": 80.0, "phi": 1.0}], "x")]:
    etat = ET.nouvel_etat()
    lib = {"Nom (modèle, constructeur)": nom, "Type d'appuis": typ, "Longueur châssis (m)": lng, "Largeur châssis (m)": lrg,
           "Flèche en projection (m)": fl, "Source (document, date, page)": src, "__appuis__": pd.DataFrame(appuis)}
    installer(FauxSt(Session(), boutons={"Enregistrer la fiche"}, libelles=lib))
    try:
        CP._dialogue_bibliotheque.__wrapped__(etat, ET.cas_actif(etat))
    except Relance:
        pass
    attendu = OP.fiche_engin(nom, typ, lng, lrg, fl, appuis, src)
    if js(etat["fiches"]["engins"]) != js([attendu]):
        eng_ko.append((nom, etat["fiches"]["engins"], attendu))
chk("« Nouvelle fiche d'engin » : la fiche ajoutée par l'écran = operations.fiche_engin (3 fiches, au bit près)", not eng_ko, eng_ko[:2])
chk("les défauts du formulaire d'engin sont ceux de l'écran (4 appuis 300 × 300 à ± 2,30 m, châssis 5,0 × 2,4, flèche 3,0)",
    OP.FICHE_ENGIN_DEFAUT == {"longueur": 5.0, "largeur": 2.4, "fleche": 3.0}
    and "{\"nom\": \"P1\", \"dx\": 2.3, \"dy\": -2.3, \"a\": 0.30, \"b\": 0.30, \"P\": 0.0, \"phi\": 1.0}".replace("\"", "\"") is not None
    and all(f'"nom": "{a["nom"]}", "dx": {a["dx"]}, "dy": {a["dy"]}' in open("modules/charges_plancher.py", encoding="utf-8").read()
            for a in OP.APPUIS_FICHE_DEFAUT))
src_ecran = open("modules/charges_plancher.py", encoding="utf-8").read()
chk("les listes de l'écran sont celles d'operations.py (types, états, familles, matériaux, rectangle)",
    OP.TYPES == CP.TYPES and OP.ETATS_H == CP.ETATS_H and OP.FAMILLES == CP.FAMILLES
    and f'["S235", "S355", "Bois C24", "Azobé", "OSB", "Autre"]' in src_ecran and OP.MATERIAUX == ["S235", "S355", "Bois C24", "Azobé", "OSB", "Autre"]
    and OP.RECTANGLE in src_ecran and json.dumps(FY_ECRAN) in src_ecran and tuple(FY_ECRAN) == OP.ACIERS_MATERIAU)


# ------------------------------------------------------------------ 4. ce que le site fait de plus : refuser, dire
print("\n=== 4. Les défauts de l'écran : reproduits par le moteur, refusés ou dits par le site ===")
e = W.nouvel_etat()
refus = {k: W.modifier(copy.deepcopy(e), ch, v) for k, ch, v in [
    ("portée < 0,5 m (l'écran la bornait en silence)", ["plancher", "L"], "0,2"),
    ("nombre d'éléments décimal (l'écran l'arrondissait)", ["plancher", "hourdis", "n_elements"], "7,5"),
    ("M_Rd négatif", ["plancher", "hourdis", "M_Rd"], "-10"),
    ("γQ nul", ["params", "gamma_Q"], "0"),
    ("part du tranchant > 1", ["params", "part_tranchant_element"], "1,2"),
    ("fck(t) sous la plus petite classe (l'écran plantait au calcul)", ["plancher", "dalle", "fck_t"], "5"),
    ("charge d'étançon illisible", ["plancher", "q_presentes"], "beaucoup")]}
chk("le site refuse, avec un message, les saisies que l'écran ramenait en silence à une valeur fausse", all(refus.values()),
    [k for k, v in refus.items() if not v])
e = W.exemple("hourdis")
avant = js(e)
W.modifier(e, ["plancher", "hourdis", "M_Rd"], "-5")
chk("une saisie refusée laisse la note intacte", js(e) == avant)
# total « kN au total » de l'écran : les charges linéaires et surfaciques n'y entrent pas (défaut reproduit et écrit)
e = W.exemple("hourdis")
cas = ET.cas_actif(e)
chk("défaut de l'écran reproduit : le total « kN » de l'étape Charges ignore les files d'étais et les stocks (250 kN : E1 + T1 seulement)",
    OP.total_charges(cas) == 250.0 and any(c["type"] == "surfacique" for c in cas["charges"]))
# proposition : une seconde proposition reprend l'identifiant d'une filière déjà appliquée (« F1p0 »)
base = W.exemple("hourdis")
W._faire(base, (["appuis", 4, "repartiteur"], "aucun"), (["filieres", 0, "-"], "1"), (["charges", 1, "P"], "120"))
W._faire(base, (["proposition", "+"], "1"), (["proposition", "appliquer"], "1"))
W._faire(base, (["appuis", 1, "repartiteur"], "aucun"), (["charges", 0, "P", 1], "70"))
c = ET.cas_actif(base)
ids_avant = [f["id"] for f in c["filieres"]]
r = W._calculer(base, c)
# l'écran d'origine : son bouton « Proposer », puis « Appliquer »
s_ = Session()
installer(FauxSt(s_))
CP._proposer(base, copy.deepcopy(c), r["res"], r["plancher"], r["index"])
p_ecran = s_[CP.P + "proposition"]
c_ecran = copy.deepcopy(c)
installer(FauxSt(Session({CP.P + "proposition": p_ecran}), boutons={CP.P + "btn_appliquer"}))
try:
    CP._carte_resultat(base, c_ecran, r["res"], r["plancher"], r["index"])
except Relance:
    pass
ids_ecran = [f["id"] for f in c_ecran["filieres"]]
site = copy.deepcopy(base)
W._faire(site, (["proposition", "+"], "1"), (["proposition", "appliquer"], "1"))
ids_site = [f["id"] for f in ET.cas_actif(site)["filieres"]]
chk("défaut de l'écran : une seconde proposition reprend l'identifiant d'une filière déjà appliquée (deux « F1p0 ») ; le site en donne un libre",
    p_ecran["trouve"] and len(set(ids_ecran)) < len(ids_ecran) and len(set(ids_site)) == len(ids_site) == len(ids_ecran),
    (ids_avant, ids_ecran, ids_site))
chk("… et le site applique la MÊME proposition (mêmes profilés, mêmes positions), seuls les identifiants changent",
    [(f["nom"], f["x"], f["y"], f["longueur"]) for f in ET.cas_actif(site)["filieres"]] == [(f["nom"], f["x"], f["y"], f["longueur"]) for f in c_ecran["filieres"]])


# ------------------------------------------------------------------ 5. mutations : une copie altérée d'operations.py rougit
print("\n=== 5. Mutations : chaque altération d'operations.py fait rougir la parité ===")
SOURCE_OP = open(os.path.join("plancher", "charges", "operations.py"), encoding="utf-8").read()


def module_mute(ancien, neuf):
    assert SOURCE_OP.count(ancien) == 1, ancien
    spec = importlib.util.spec_from_loader("plancher.charges._mutant", loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__package__ = "plancher.charges"
    exec(compile(SOURCE_OP.replace(ancien, neuf), "operations_mutant.py", "exec"), m.__dict__)
    return m


def parite(op) -> bool:
    """La parité sur un échantillon, avec le module ``op`` à la place d'operations.py : True si tout concorde."""
    for nom, etat in CAS[:60]:
        f, vus, exc, site = memo[nom]
        if exc is not None or not vus["verifier"]:
            continue
        cas = ET.cas_actif(copy.deepcopy(etat))
        res = vus["verifier"][0]
        plancher, _, _, _, index = ET.construire(etat, cas)
        cap = textes(f, "caption")
        if (a_l_ecran(op.resume_plancher(cas)) not in cap
                or f"{len(cas['charges'])} objet(s) · {a_l_ecran(op.fmt(op.total_charges(cas), 0))} kN au total" not in cap):
            return False
        carte = next((b for b in textes(f, "markdown") if '<div class="chp-res">' in b), "")
        if [(lab, int(p)) for lab, p in RE_BARRE.findall(carte)] != [(lab, int(f"{t * 100:.0f}")) for _, lab, t in op.barres(res)]:
            return False
        for c in [c for c in cas["charges"] if c["type"] == "engin"]:
            vu = op.appuis_engin(cas, res, plancher, index, c["ref"])
            ref_ = OP.appuis_engin(cas, res, plancher, index, c["ref"])
            if js(vu) != js(ref_):
                return False
    # la proposition : celle que l'écran a faite (section 2), sur les premières notes non conformes
    for nom in list(PROP_ECRAN)[:6]:
        etat = dict(CAS)[nom]
        cas = ET.cas_actif(copy.deepcopy(etat))
        res = memo[nom][1]["verifier"][0]
        plancher, _, _, _, index = ET.construire(etat, cas)
        try:
            if js(PROP_ECRAN[nom]) != js(prop_a_l_ecran(op.proposer_filiere(etat, copy.deepcopy(cas), res, plancher, index))):
                return False
        except Exception:  # noqa: BLE001
            return False
    for s_ in ["0:0.5, 1:0.25", "0:0,5 ; 1:0,25", "2:0.1, 0:0.8"]:
        try:
            if js(op.lire_parts_annexe_c(s_)) != js(OP.lire_parts_annexe_c(s_)):
                return False
        except Exception:  # noqa: BLE001
            return False
    for args in [("plateau", "P", "S355", 0.0, 210000.0, 0.0, "", 600.0, 600.0, 25.0, OP.RECTANGLE),
                 ("filiere", "F", "Bois C24", 14.8, 11000.0, 8.0, "", 75.0, 225.0, 20.0, OP.RECTANGLE),
                 ("filiere", "R", "S235", 0.0, 210000.0, 0.0, "", 30.0, 200.0, 20.0, OP.RECTANGLE),
                 ("filiere", "H", "S235", 0.0, 210000.0, 0.0, "", 600.0, 600.0, 20.0, "HEB 300")]:
        if js(op.fiche_repartiteur(*args)) != js(OP.fiche_repartiteur(*args)):
            return False
    return True


chk("la parité d'échantillon passe avec operations.py tel quel (témoin des mutations)", parite(OP))
MUTATIONS = [
    ("seuil du défaut des éléments (> 100 % → > 90 %)", 'if e["taux"] > 1.0}', 'if e["taux"] > 0.9}'),
    ("identifiant des filières proposées (p0 → p1)", 'fid = ET.ref_libre(cas, "F") + f"p{len(fils)}"', 'fid = ET.ref_libre(cas, "F") + f"p{len(fils) + 1}"'),
    ("ordre des candidats (masse décroissante)", "BIB.candidats_filieres(3.6)]", "reversed(BIB.candidats_filieres(3.6))]"),
    ("f_y d'un plateau sans son épaisseur (t ≤ 16 mm)", "        ep = float(t)\n", "        ep = 1.0\n"),
    ("f_y d'un rectangle à sa plus grande dimension", "        ep = min(float(A), float(B))\n", "        ep = max(float(A), float(B))\n"),
    ("f_y d'un profilé à son âme", "        ep = BIB.paroi_profil(BIB.profils()[profil])\n", "        ep = BIB.profils()[profil][\"tw\"]\n"),
    ("barres : l'attention n'est plus chiffrée", 'v["statut"] in ("ok", "attention", "nok")]', 'v["statut"] in ("ok", "nok")]'),
    ("total : les étançons oubliés", 'else c.get("P", 0.0) for c', 'else 0.0 for c'),
    ("résumé : la chape en cm", "EC.saisie(h['chape']['epaisseur'] * 1e3)} mm", "EC.saisie(h['chape']['epaisseur'] * 1e2)} mm"),
    ("annexe C : la virgule décimale refusée (l'ancienne lecture)", 'parts[int(m.group(1))] = float(m.group(2).replace(",", "."))',
     'parts[int(m.group(1))] = float(m.group(2))'),
    ("appuis : l'élément pris à droite (y0 < y ≤ y1)", "    el = plancher.element_de(y)\n",
     "    el = next((x for x in plancher.elements() if x.y0 < y <= x.y1), None)\n"),
    ("répartiteur : plateau seul pris en compte", 'or (el and el.nom in defauts and cas["repartiteurs"].get(ref, {}).get("type") == "plateau")', ''),
]
for desc, ancien, neuf in MUTATIONS:
    try:
        mu = module_mute(ancien, neuf)
        rougit = not parite(mu)
    except Exception as e:  # noqa: BLE001 — une mutation qui casse le module rougit aussi
        rougit, desc = True, desc + f" ({type(e).__name__})"
    chk(f"mutation « {desc} » : la parité rougit", rougit)

installer(FauxSt())
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
