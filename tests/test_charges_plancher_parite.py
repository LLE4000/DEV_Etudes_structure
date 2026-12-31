# -*- coding: utf-8 -*-
"""Charges sur plancher : la PARITÉ du site « Stab Méthodes » (api_web/plancher.py + plancher/charges/operations.py)
avec l'écran Streamlit modules/charges_plancher.py — une PARITÉ GELÉE depuis le retrait de l'application Streamlit
(27/12/2026, migration vers le seul site, étape 3). Chaque contrôle rougit si l'on retire ce qu'il protège.

Jusqu'au commit a5c3cf62, l'écran Streamlit était EXÉCUTÉ, sans navigateur, avec un faux module d'écran qui enregistrait ce
qu'il aurait affiché, et le site lui était comparé note par note (44 contrôles verts ce jour-là). L'écran n'existe plus ;
ce qu'il donnait est gardé de deux façons :

  · ce que le site donnait À L'IDENTIQUE — le résultat du moteur, le résumé, le total, les barres, le tableau des appuis,
    le balayage, la proposition de filière et la note où elle est appliquée — est GELÉ : sur les mêmes notes, tirées de
    la même graine, ce que le site donne a l'empreinte prise sur un code dont le chemin du site est celui de a5c3cf62
    (tests/parite_gelee/charges_plancher_parite.json) ;
  · ce que l'écran donnait D'AUTRE, et que le site ne redonne pas — les exceptions qui l'arrêtaient, sa phrase du
    balayage, ses propositions là où elles différaient, les textes qu'il affichait, ce que ses formulaires lisaient et
    écrivaient, ses listes — a été RELEVÉ sur l'écran lui-même, exécuté une dernière fois
    (tests/parite_gelee/plancher_ecran.json).

  1. Le calcul (132 notes : 120 tirées au hasard, graine fixe, plus des cas choisis) : le résultat que le site calcule
     (api_web.plancher._calculer) est celui que ``verification.verifier`` rendait à l'écran, AU BIT PRÈS (gel) ; là où
     l'écran s'arrêtait sur une exception, le site ne calcule pas et dit pourquoi.
  2. Ce que l'écran COMPOSAIT : la ligne de résumé de l'étape Plancher, le total de l'étape Charges, les barres de la
     carte Résultat, le compte des lignes non vérifiées, le tableau « Appuis de E1 » (charges au bit près, répartiteur,
     élément, taux), le balayage (enveloppe au bit près et sa phrase), la proposition de filière (au bit près), son
     texte, « Appliquer la proposition ».
  3. Les FORMULAIRES : « Parts annexe C » (lecture identique, exceptions comprises), « Nouvel élément de
     répartition », « Nouvelle fiche d'engin » — la fiche que l'écran ajoutait est celle d'operations.py.
  4. Les DÉFAUTS de l'écran Streamlit, reproduits par le moteur et refusés ou signalés par le site (une saisie que
     l'écran ramenait en silence à une valeur fausse est refusée, les plantages sont rendus lisibles).
  5. MUTATIONS : des copies altérées d'operations.py (un seuil, un arrondi, une table, un ordre) font rougir la parité.

    /usr/bin/python3.12 tests/test_charges_plancher_parite.py
"""
import copy
import importlib.util
import json
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from plancher.charges import bibliotheque as BIB  # noqa: E402
from plancher.charges import etat as ET  # noqa: E402
from plancher.charges import operations as OP  # noqa: E402

from api_web import plancher as W  # noqa: E402

from parite_gelee import Gel, conclure  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:700]}]" if info and not cond else ""))


def js(x) -> str:
    """Le texte JSON d'un résultat : deux résultats égaux au bit près ont le même texte (repr des flottants)."""
    return json.dumps(x, sort_keys=True, ensure_ascii=False, default=str)


# ------------------------------------------------------------------ l'écran d'origine : gelé, et relevé
# (27/12/2026, migration vers le seul site, étape 3) L'écran Streamlit n'est plus exécuté : il n'existe plus. ``GEL`` porte
# l'empreinte de ce que le site donnait à l'identique de lui ; ``ECRAN`` est le relevé de ce qu'il donnait d'autre, pris sur
# l'écran exécuté une dernière fois au commit a5c3cf62 (les 44 contrôles de cette suite y étaient verts).
GEL = Gel("charges_plancher_parite")
with open(os.path.join(RACINE, "tests", "parite_gelee", "plancher_ecran.json"), encoding="utf-8") as fh:
    ECRAN = json.load(fh)


def mots_du_gel(t):
    """Un résultat avec les mots d'AVANT (écart NOMMÉ, 31/12/2026, charte E29 : un nombre et ce qu'il compte s'accordent) :
    « pour une charge — sa réaction », « pour 3 charges — leur réaction » s'écrivaient « pour 3 charge(s) — leur réaction ».
    Rien d'autre du résultat n'a changé : l'empreinte gelée revient au bit près."""
    t = t.replace("pour une charge — sa réaction d'appui", "pour 1 charge(s) — leur réaction d'appui")
    return re.sub(r"pour (\d+) charges — leur réaction d'appui", r"pour \1 charge(s) — leur réaction d'appui", t)


def relu(x):
    """Un objet tel qu'il se fige : son texte JSON relu — les clés en texte, les tuples en listes (la comparaison d'origine
    portait sur ce texte : « au bit près, texte JSON identique »)."""
    return json.loads(js(x))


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
# (insécables autour de « × » et devant son unité) ; l'écran d'origine écrivait par ``_fmt``
# (espace ordinaire, trait d'union, demi au pair, « -0,00 ») et à l'espace ordinaire. Il était donc REJOUÉ avec
# l'écrivain du site à la place de ``_fmt`` (son relevé a été pris ainsi), et un texte du site se compare au sien, ses insécables ramenées à l'espace
# ordinaire : ces deux substitutions, et elles seules — tout autre écart (gabarit, valeur, composition) rougit comme avant.
A_L_ECRAN = str.maketrans({"\u00a0": " ", "\u202f": " ", "\u2212": "-"})


def fmt_ecran(x, nd=2):
    """L'écrivain de l'écran d'origine (``_fmt`` de modules/charges_plancher.py), recopié le jour de son retrait : le témoin
    de l'écart nommé."""
    return f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")


def a_l_ecran(s: str) -> str:
    """Le texte du site écrit avec les blancs et le tiret de l'écran d'origine (l'écart nommé ci-dessus, rien d'autre)."""
    return s.translate(A_L_ECRAN)


def prop_a_l_ecran(p: dict) -> dict:
    """Une proposition du site, son texte écrit avec les blancs de l'écran d'origine (l'écart nommé)."""
    return {**p, "texte": a_l_ecran(p["texte"])} if "texte" in p else p


def fmt_du_site(x, nd=2) -> str:
    """L'écrivain du site, avec les blancs et le tiret de l'écran : celui qui tenait la place de ``_fmt`` dans l'écran rejoué."""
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
    and a_l_ecran(OP.resume_plancher(_h)) == ECRAN["resume_hourdis"]
    and OP.fmt(-1234.5) == "\u22121\u202f234,50" and fmt_du_site(-1234.5) == fmt_ecran(-1234.5) == "-1 234,50"
    and (OP.fmt(172.5, 0), fmt_ecran(172.5, 0)) == ("173", "172") and (OP.fmt(-0.0), fmt_ecran(-0.0)) == ("0,00", "-0,00")
    and all(fmt_du_site(x, nd) == fmt_ecran(x, nd) for x in (0.0, 1.0, 7.2, 12.34, 1234.567, -3.25, 1e6) for nd in (0, 2)
            if nd == 2 or abs(x) >= 10 or float(x).is_integer())
    and (fmt_du_site(7.2, 0), fmt_ecran(7.2, 0)) == ("7,2", "7") and (fmt_du_site(-3.25, 0), fmt_ecran(-3.25, 0)) == ("-3,25", "-3")
    and (OP.fmt(0.0432, 1), fmt_ecran(0.0432, 1)) == ("0,0432", "0,0"),
    (OP.resume_plancher(_h), ECRAN["resume_hourdis"], OP.fmt(172.5, 0), OP.fmt(-0.0)))


# ------------------------------------------------------------------ 1. le calcul, au bit près
print("\n=== 1. Le calcul : le résultat du moteur au site, comparé au bit près à celui que l'écran Streamlit obtenait (gel) ===")
stats = {"calc": 0, "refus": 0, "plante": 0, "nok": 0, "ok": 0, "hourdis": 0, "dalle": 0, "predalle": 0, "plateau": 0, "filiere": 0,
         "local": 0, "joint": 0, "fissuration": 0, "engins": 0}
ecarts = []
memo = {}
for nom, etat in CAS:
    cas = ET.cas_actif(copy.deepcopy(etat))
    site = W._calculer(etat, cas)
    memo[nom] = site
    stats[cas["plancher"]["type"]] += 1
    stats["engins"] += sum(1 for c in cas["charges"] if c["type"] == "engin")
    arret = ECRAN["arrets"].get(nom)                 # [le type de l'exception qui arrêtait l'écran sur cette note, son texte] — relevés
    if arret is not None:
        stats["plante"] += 1
        # (24/12/2026, recalcul 19 — le contrôle SUIT : une valeur que la saisie refuse, venue d'un fichier, se dit AVANT tout calcul)
        if "res" in site or not (site.get("a_corriger") or arret[1] in site.get("erreur", "")):
            ecarts.append((nom, "l'écran s'arrêtait", arret, site.get("erreur")))
        continue
    if "res" not in site:
        # (l'écran calculait chacune des autres notes : aucune ne s'y arrêtait sur « Donnée manquante »)
        ecarts.append((nom, "le site ne calcule plus", site.get("erreur")))
        continue
    r_site = site["res"]
    if not GEL.tenir(f"1 · {nom}", json.loads(mots_du_gel(js(r_site)))):
        ecarts.append((nom, "résultats différents"))
        continue
    stats["calc"] += 1
    stats[r_site["statut"] if r_site["statut"] in ("refus", "nok") else "ok"] += 1
    for v in r_site["verifications"]:
        if v["famille"] in stats:
            stats[v["famille"]] += 1
chk(f"{len(CAS)} notes : le résultat du moteur au site = celui que l'écran Streamlit obtenait, AU BIT PRÈS (texte JSON identique) — parité gelée",
    not ecarts and stats["plante"] == len(ECRAN["arrets"]) and stats["calc"] + stats["plante"] == len(CAS), ecarts[:3])
chk(f"couverture : {stats}", stats["calc"] >= 80 and stats["refus"] >= 3 and stats["nok"] >= 10 and stats["ok"] >= 10 and stats["plante"] >= 1
    and min(stats["hourdis"], stats["dalle"], stats["predalle"]) >= 10 and min(stats["plateau"], stats["filiere"], stats["local"], stats["joint"]) >= 3,
    stats)
# (ce qui arrêtait l'écran est RELEVÉ — le type de l'exception, son texte ; ce que le site en dit est rejoué)
nom_ = "madrier 600 × 200 sous un pied 300 × 300 (l'écran s'arrête)"
exc, site = ECRAN["arrets"][nom_], memo[nom_]
chk("défaut de l'écran : un madrier plus étroit que le pied ARRÊTE l'écran Streamlit (ValueError non rattrapée) ; le site l'écrit",
    exc[0] == "ValueError" and "Empreinte plus grande que le plateau" in site.get("erreur", ""), (exc, site.get("erreur")))
nom_ = "parts annexe C « 0:0,5 » lues {0: 0} par l'écran (division par zéro)"
exc, site = ECRAN["arrets"][nom_], memo[nom_]
chk("défaut de l'écran : des parts nulles ({0: 0}, ce que l'écran lit dans « 0:0,5 ») ARRÊTENT l'écran (division par zéro) ; le site l'écrit",
    # (24/12/2026, recalcul 19 — SUIT : avant « Calcul impossible : … », sur l'exception → après la valeur nommée, comme à la saisie)
    exc[0] == "ZeroDivisionError" and "res" not in site and site.get("erreur", "").startswith("À corriger avant le calcul : Parts annexe C : "),
    (exc, site.get("erreur")))
e = W.nouvel_etat()
# (lot DH, K4.2 : le site lit « 0:0,5 » à la française — la part 0,5 —, là où l'écran lisait {0: 0} en silence ; un rang 0
#  seul à 0,5 reste refusé par le site, la somme des parts n'y fait pas 1)
chk("le site lit « 0:0,5 ; 1:0,25 » à la française ({0: 0,5 ; 1: 0,25} — l'écran lisait {0: 0} en silence) et refuse "
    "« 0:0,5 » seul (0,5 + 2 × 0 ≠ 1)",
    W.modifier(copy.deepcopy(e), ["plancher", "hourdis", "parts_annexe_C"], "0:0,5") is not None
    and W.modifier(e, ["plancher", "hourdis", "parts_annexe_C"], "0:0,5 ; 1:0,25") is None
    and ET.cas_actif(e)["plancher"]["hourdis"]["parts_annexe_C"] == {"0": 0.5, "1": 0.25})


# ------------------------------------------------------------------ 2. ce que l'écran composait
print("\n=== 2. Ce que l'écran composait : résumés, barres, tableau des appuis, balayage, proposition ===")
mauvais = {"resume": [], "total": [], "barres": [], "nv": [], "appuis": [], "balayage": [], "texte_bal": []}
n_app = n_bal = 0


def total_a_l_ecran(op, cas) -> str:
    """La ligne du total de l'étape Charges, telle que l'écran l'écrivait."""
    return f"{len(cas['charges'])} objet(s) · {a_l_ecran(op.fmt(op.total_charges(cas), 0))} kN au total"


def barres_lues(op, res) -> list:
    """Les barres de la carte Résultat telles qu'elles se lisaient à l'écran : le libellé et le pourcentage entier."""
    return [(lab, int(f"{t * 100:.0f}")) for _, lab, t in op.barres(res)]


# ÉCART NOMMÉ (24/12/2026, constats 04 et 05 du recalcul ; docs/plancher/CHARGES_PLANCHER.md § 14) : la phrase des positions
# admissibles. L'écran d'origine écrivait le minimum et le maximum des positions d'un seul tenant — le milieu de la
# portée, où l'engin ne passe pas, y était dit admissible — et « Aucune position admissible le long de la portée… » sans dire qu'un
# répartiteur est exigé partout ; le site écrit chaque zone et le dit. Une seule zone, ou aucune pour une autre raison : le même texte.
def phrase_d_avant(b) -> str:
    xa = b["x_admissibles"]
    if not xa:
        return "Aucune position admissible le long de la portée avec les charges et répartiteurs actuels."
    return (f"Positions admissibles du centre de l'engin : de {fmt_du_site(min(xa))} à {fmt_du_site(max(xa))} m par pas de 10 cm "
            f"({len(xa)} positions sur {len(b['points'])}).")


def phrase_paritaire(b, legendes) -> bool:
    """L'écran écrivait sa phrase (min et max) : ``legendes`` la porte, relevée. Celle du site est la même, sauf dans les cas de l'écart
    nommé — et, avec des positions « à vérifier » (réunion des deux parts du second audit, 24/12/2026), le site les nomme en plus : sans ce
    qu'il en dit, le même texte ; s'il n'y a qu'elles, sa phrase commence par elles, et celle de l'écran disait « aucune »."""
    if not b["zones"] and b["zones_a_verifier"]:
        return phrase_d_avant(b) in legendes and OP.legende_balayage(b).startswith("Positions à vérifier du centre de l'engin : ")
    ecart = len(b["zones"]) > 1 or (not b["zones"] and b["repartiteur_exige"]) or any(x0 == x1 for x0, x1 in b["zones"])
    phrase, _, reserve = a_l_ecran(OP.legende_balayage(b)).partition(" ; à vérifier : ")
    phrase += "." if reserve else ""
    return phrase_d_avant(b) in legendes and (phrase == phrase_d_avant(b)) != ecart and bool(reserve) == bool(b["zones_a_verifier"])


# ÉCART NOMMÉ (24/12/2026, constat 14) : le tableau « Appuis de E1 ». L'écran d'origine cherchait l'élément d'un pied par y0 ≤ y < y1 :
# un pied posé sur le bord y = B du plancher n'y avait ni élément ni taux (« — », « — »). Le site lit le dernier élément, qui le porte
# (plancher.element_de), comme il le faisait déjà d'un étançon. Tout le reste du tableau : au bit près.
def appuis_d_avant(lignes, plancher, index):
    y = {e.ref: e.y for e in index["empreintes"].values()}
    lignes = [dict(li, element=None, taux=None) if y[li["ref"]] >= plancher.elements()[-1].y1 else li for li in lignes]
    return [(li["appui"], repr(float(li["charge"])), li["repartiteur"], li["element"] or "—",
             f"{li['taux'] * 100:.0f} %" if li["taux"] is not None else "—") for li in lignes]


for nom, etat in CAS:
    site = memo[nom]
    if "res" not in site:
        continue
    cas = ET.cas_actif(copy.deepcopy(etat))
    res = site["res"]
    plancher, _, _, _, index = ET.construire(etat, cas)
    # résumé de l'étape Plancher et total de l'étape Charges, tels que l'écran les écrivait
    if not GEL.tenir(f"2 · résumé · {nom}", a_l_ecran(OP.resume_plancher(cas))):
        mauvais["resume"].append(nom)
    if not GEL.tenir(f"2 · total · {nom}", total_a_l_ecran(OP, cas)):
        mauvais["total"].append(nom)
    # les barres de la carte Résultat et le compte des lignes non vérifiées
    if not GEL.tenir(f"2 · barres · {nom}", barres_lues(OP, res)):
        mauvais["barres"].append((nom, OP.barres(res)))
    if not GEL.tenir(f"2 · non vérifiées · {nom}", len(OP.non_verifies(res))):
        mauvais["nv"].append(nom)
    # le tableau « Appuis de E1 » tel que l'écran le composait (charges au bit près ; l'écart nommé du bord compris)
    for c in [c for c in cas["charges"] if c["type"] == "engin"][:1]:
        n_app += 1
        if not GEL.tenir(f"2 · appuis · {nom}", appuis_d_avant(OP.appuis_engin(cas, res, plancher, index, c["ref"]), plancher, index)):
            mauvais["appuis"].append(nom)
    # le balayage, sur les notes où l'écran l'a montré : l'enveloppe au bit près (gel), la phrase des positions admissibles (relevée)
    if nom in ECRAN["phrases_balayage"]:
        n_bal += 1
        b = OP.balayage(etat, cas, res, next(c["ref"] for c in cas["charges"] if c["type"] == "engin"))
        if not GEL.tenir(f"2 · balayage · {nom}", relu(b["balayage"])):
            mauvais["balayage"].append(nom)
        if not phrase_paritaire(b["balayage"], [ECRAN["phrases_balayage"][nom]]):
            mauvais["texte_bal"].append(nom)
for k, lst in mauvais.items():
    chk(f"composé par l'écran = operations.py : {k} ({len(lst)} écart(s)) — parité gelée", not lst, lst[:2])
chk(f"le tableau des appuis a été comparé sur {n_app} notes, le balayage sur {n_bal}", n_app >= 30 and n_bal >= 10 and n_bal == len(ECRAN["phrases_balayage"]),
    (n_app, n_bal))
# l'écart nommé de la phrase, sur ses deux états : la phrase de l'écran (relevée), le site exécuté (son enveloppe : gelée)
ecart_bal = {}
for nom, gab, P, typ, plaque in (("deux zones", "Étançon · semelle 150 × 150", "25", "SP 200-4X", "plateau:Tôle acier S235 · 600 × 600 × 20"),
                                 ("répartiteur exigé partout", "Nacelle ciseaux · gabarit", "8", "SP 320-11", "aucun")):
    e = W._faire(W.nouvel_etat(), (["plancher", "hourdis", "type_cat"], typ + " · Ergon 2018"), (["charges", "+engin"], gab))
    W._faire(e, *[(["charges", 0, "P", j], P) for j in range(len(ET.gabarits(e)[gab]["appuis"]))], (["appuis", 0, "repartiteur"], plaque))
    cas = ET.cas_actif(e)
    b = OP.balayage(e, cas, W._calculer(e, cas)["res"], "E1")["balayage"]
    ecart_bal[nom] = (GEL.tenir(f"2 · écart du balayage · {nom}", relu(b)) and phrase_paritaire(b, [ECRAN["phrases_balayage_ecart"][nom]]),
                      phrase_d_avant(b), OP.legende_balayage(b))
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
lu, lignes = [tuple(x) for x in ECRAN["appuis_bord"]], OP.appuis_engin(cas, calc_["res"], calc_["plancher"], calc_["index"], "E1")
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


# la proposition de filière : operations.proposer_filiere contre ce que l'écran proposait (_proposer, le bouton « Proposer… »)
props, n_prop, n_trouve, n_file = [], 0, 0, 0
PROPOSEES = []                                         # les notes dont la proposition est gelée, dans l'ordre (les mutations les rejouent)
for nom, etat in CAS:
    site = memo[nom]
    if "res" not in site or site["res"]["statut"] != "nok" or n_prop >= 16:
        continue
    cas = ET.cas_actif(copy.deepcopy(etat))
    res = site["res"]
    plancher, _, _, _, index = ET.construire(etat, cas)
    try:
        p_site = OP.proposer_filiere(etat, copy.deepcopy(cas), res, plancher, index)
    except Exception as e:  # noqa: BLE001
        p_site = {"exception": repr(e)}
    n_prop += 1
    n_trouve += bool(p_site.get("trouve"))
    PROPOSEES.append(nom)
    if not GEL.tenir(f"2 · proposition · {nom}", relu(prop_a_l_ecran(p_site))) or nom not in ECRAN["textes_proposition"]:
        props.append(nom)
        continue
    if nom in ECRAN["propositions_autres"]:               # l'écran proposait autre chose : ce ne peut être que l'écart nommé
        if "exception" in p_site or not (appuis_en_file(index, plancher) or gene(p_site)) or recouvre(etat, cas, p_site):
            props.append(nom)
            continue
        n_file += 1                                       # (l'écart nommé : la proposition du site, sans deux pièces au même endroit)
    if "exception" in p_site:
        continue
    # le texte que l'écran affichait (relevé), puis « Appliquer la proposition » (la note qu'il rendait : gelée)
    vu = ECRAN["textes_proposition"][nom]
    if OP.phrase_proposition(p_site).replace(gene(p_site), "") not in vu or gene(p_site) not in OP.phrase_proposition(p_site):
        props.append((nom, "texte", vu[:1]))
    if p_site["trouve"]:
        c_site = copy.deepcopy(cas)
        OP.appliquer_proposition(c_site, p_site)
        if not GEL.tenir(f"2 · proposition appliquée · {nom}", relu(c_site)):
            props.append((nom, "appliquer"))
chk(f"proposition de filière ({n_prop} notes non conformes, {n_trouve} trouvées) : écran = operations.py au bit près, même texte, même « Appliquer » "
    f"— sauf l'écart nommé des appuis en file, ou d'une filière déjà posée ({n_file} notes) ; parité gelée", not props and n_prop >= 10 and n_trouve >= 2 and n_prop - n_file >= 8
    and n_file == len(ECRAN["propositions_autres"]) and PROPOSEES == list(ECRAN["textes_proposition"]), (props[:3], n_prop, n_trouve, n_file))
# … l'écart nommé, sur son état : MT 1840, 4 × 80 kN en x 2,79, SPN 200-4-6x, L 6,5
e = W._faire(W.nouvel_etat(), (["plancher", "L"], "6,5"), (["plancher", "hourdis", "type_cat"], "SPN 200-4-6x · Ergon 2018"),
             (["charges", "+engin"], next(g for g in ET.gabarits(W.nouvel_etat()) if "MT 1840" in g and "déplacement" in g)))
W._faire(e, *[(["charges", 0, "P", j], "80") for j in range(4)], (["charges", 0, "x"], "2,79"))
cas = ET.cas_actif(e)
r_ = W._calculer(e, cas)
# (ce que l'écran proposait sur cet état est RELEVÉ ; ce que le site propose est rejoué)
vieux, neuf = ECRAN["propositions_ecarts"]["essieu"], OP.proposer_filiere(e, copy.deepcopy(cas), r_["res"], r_["plancher"], r_["index"])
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
# (ce que l'écran proposait sur cet état est RELEVÉ ; ce que le site propose est rejoué)
vieux, neuf = ECRAN["propositions_ecarts"]["filiere_posee"], OP.proposer_filiere(e, copy.deepcopy(cas), r_["res"], r_["plancher"], r_["index"])
chk("écart nommé, une filière déjà posée : à l'écran d'origine une seconde de 2,40 m par-dessus sur 0,60 m ; au site aucune, et le texte nomme celle qui "
    "tient la place",
    vieux["trouve"] and [(f["longueur"], f["y"]) for f in vieux["filieres"]] == [(2.4, 6.6)] and recouvre(e, cas, vieux) and not neuf["trouve"]
    and " sous 100 % sans recouvrir F1 · HEB 140 (" in OP.phrase_proposition(neuf), (vieux.get("texte"), OP.phrase_proposition(neuf)))


# ------------------------------------------------------------------ 3. les formulaires
print("\n=== 3. Les formulaires de l'écran : parts annexe C, nouvel élément, nouvelle fiche d'engin ===")
parts_ko = []
for s_, e_ecran in ECRAN["parts"]:       # (la saisie, ce que l'écran en lisait : le texte JSON des parts, ou le nom de son exception) — relevés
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
    {s_: site for s_, _ecran, site in parts_ko} == ECARTS_PARTS and len(ECRAN["parts"]) == 12, parts_ko)
chk("« Parts annexe C » : l'écriture du site, relue, rend les mêmes parts (« 0:0,5 ; 1:0,25 » ; une part de six décimales "
    "gardée) ; l'ancienne écriture de l'écran se lit à l'identique",
    OP.texte_parts_annexe_c({0: 0.5, 1: 0.25}) == "0:0,5 ; 1:0,25"
    and all(OP.lire_parts_annexe_c(OP.texte_parts_annexe_c(d)) == d for d in ({0: 0.5, 1: 0.25}, {0: 0.6, 1: 0.15, 2: 0.05},
                                                                             {0: 0.333334, 1: 0.333333}))
    and OP.lire_parts_annexe_c(", ".join(f"{k}:{v}" for k, v in {0: 0.5, 1: 0.25}.items())) == {0: 0.5, 1: 0.25})

fiches_ko, fiches_site = [], []
FY_ECRAN = {"S235": 235.0, "S355": 355.0}      # la table de l'écran d'origine (modules/charges_plancher.py), sans épaisseur
FICHES_ECRAN = dict(ECRAN["fiches_repartiteurs"])   # nom saisi → la fiche que l'écran ajoutait, son formulaire rempli des mêmes valeurs (relevée)
for typ, nom, mat, fval, E, masse, src, A, B, t, prof in [
        ("plateau", "Plateau azobé 800", "Azobé", 18.0, 12000.0, 30.0, "fiche 2026", 800.0, 800.0, 80.0, OP.RECTANGLE),
        ("plateau", "Tôle S355", "S355", 0.0, 210000.0, 0.0, "", 600.0, 600.0, 25.0, OP.RECTANGLE),
        ("plateau", "OSB sans f", "OSB", 0.0, 4000.0, 8.0, "", 1250.0, 625.0, 18.0, OP.RECTANGLE),
        ("filiere", "Madrier C24 75×225", "Bois C24", 14.8, 11000.0, 8.0, "EN 338", 75.0, 225.0, 20.0, OP.RECTANGLE),
        ("filiere", "HEB 200 S355", "S355", 0.0, 210000.0, 61.3, "", 600.0, 600.0, 20.0, "HEB 200"),
        ("filiere", "  Espace  ", "S235", 0.0, 210000.0, 0.0, "", 100.0, 300.0, 20.0, OP.RECTANGLE)]:
    lue = FICHES_ECRAN[nom]
    attendu = OP.fiche_repartiteur(typ, nom, mat, fval, E, masse, src, A, B, t, prof)
    # ÉCART NOMMÉ (lot A, NBN EN 1993-1-1 ANB:2018 3.2.1(1), option a) : un acier sans f saisi prenait à l'écran d'origine
    # f_y = 235 / 355 sans épaisseur (FY_ECRAN) ; le site, f_y de la nuance à l'épaisseur de l'élément (OP.fy_materiau :
    # plateau t, profilé max(t_f, t_w), rectangle la plus petite dimension). Tout le reste de la fiche : au bit près.
    attendu_ecran = dict(attendu, f=FY_ECRAN[mat]) if (not fval and mat in OP.ACIERS_MATERIAU) else attendu
    if js(lue) != js(relu([attendu_ecran])):
        fiches_ko.append((nom, lue, attendu_ecran))
    fiches_site.append((nom.strip(), attendu["f"]))
chk("« Nouvel élément de répartition » : la fiche ajoutée par l'écran = operations.fiche_repartiteur (6 fiches, au bit près, sauf l'écart nommé de f_y)",
    not fiches_ko and len(FICHES_ECRAN) == 6, fiches_ko[:2])
chk("… l'écart nommé : f_y de la nuance à l'épaisseur — tôle S355 de 25 mm → 345 (tableau 3.3 ANB, 16 < t ≤ 40), HEB 200 S355 (t_f 15) → 355, "
    "rectangle S235 100 × 300 → 215 (sa plus petite dimension, 80 < t ≤ 100 mm), f saisi gardé",
    dict(fiches_site) == {"Plateau azobé 800": 18.0, "Tôle S355": 345.0, "OSB sans f": None, "Madrier C24 75×225": 14.8, "HEB 200 S355": 355.0, "Espace": 215.0},
    fiches_site)

eng_ko = []
ENGINS_ECRAN = dict(ECRAN["fiches_engins"])          # nom saisi → la fiche que l'écran ajoutait (relevée)
for nom, typ, lng, lrg, fl, appuis, src in [
        ("Grue X 12 t", "pieds", 5.5, 2.5, 4.0, [dict(a) for a in OP.APPUIS_FICHE_DEFAUT], "doc 2026 p. 4"),
        ("Nacelle Y", "roues", 2.5, 1.2, 0.0, [{"nom": "R1", "dx": 1.0, "dy": -0.5, "a": 0.2, "b": 0.25, "P": 22.5, "phi": 1.4},
                                             {"nom": "R2", "dx": -1.0, "dy": 0.5, "a": 0.2, "b": 0.25, "P": 18.0, "phi": 1.0}], ""),
        ("Chenillard", "chenilles", 4.0, 2.2, 1.5, [{"nom": "S1", "dx": 0.0, "dy": 0.0, "a": 0.4, "b": 0.4, "P": 80.0, "phi": 1.0}], "x")]:
    lue = ENGINS_ECRAN[nom]
    attendu = OP.fiche_engin(nom, typ, lng, lrg, fl, appuis, src)
    if js(lue) != js(relu([attendu])):
        eng_ko.append((nom, lue, attendu))
chk("« Nouvelle fiche d'engin » : la fiche ajoutée par l'écran = operations.fiche_engin (3 fiches, au bit près)", not eng_ko and len(ENGINS_ECRAN) == 3, eng_ko[:2])
LISTES = ECRAN["listes"]         # relevées dans le TEXTE de l'écran (modules/charges_plancher.py), le jour de son retrait
chk("les défauts du formulaire d'engin sont ceux de l'écran (4 appuis 300 × 300 à ± 2,30 m, châssis 5,0 × 2,4, flèche 3,0)",
    OP.FICHE_ENGIN_DEFAUT == {"longueur": 5.0, "largeur": 2.4, "fleche": 3.0} == LISTES["CHASSIS_DEFAUT"]
    and OP.APPUIS_FICHE_DEFAUT == LISTES["APPUIS_DEFAUT"] and len(OP.APPUIS_FICHE_DEFAUT) == 4)
chk("les listes de l'écran sont celles d'operations.py (types, états, familles, matériaux, rectangle)",
    OP.TYPES == LISTES["TYPES"] and OP.ETATS_H == LISTES["ETATS_H"] and relu(OP.FAMILLES) == LISTES["FAMILLES"]
    and OP.MATERIAUX == LISTES["MATERIAUX"] == ["S235", "S355", "Bois C24", "Azobé", "OSB", "Autre"]
    and OP.RECTANGLE == LISTES["RECTANGLE"] and FY_ECRAN == LISTES["FY"] and tuple(FY_ECRAN) == OP.ACIERS_MATERIAU)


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
# l'écran d'origine : son bouton « Proposer », puis « Appliquer » — RELEVÉS (ce qu'il trouvait, les identifiants et les filières de sa note)
seconde = ECRAN["seconde_proposition"]
ids_ecran = seconde["ids"]
site = copy.deepcopy(base)
W._faire(site, (["proposition", "+"], "1"), (["proposition", "appliquer"], "1"))
ids_site = [f["id"] for f in ET.cas_actif(site)["filieres"]]
chk("défaut de l'écran : une seconde proposition reprend l'identifiant d'une filière déjà appliquée (deux « F1p0 ») ; le site en donne un libre",
    seconde["trouve"] and len(set(ids_ecran)) < len(ids_ecran) and len(set(ids_site)) == len(ids_site) == len(ids_ecran),
    (ids_avant, ids_ecran, ids_site))
chk("… et le site applique la MÊME proposition (mêmes profilés, mêmes positions), seuls les identifiants changent",
    [(f["nom"], f["x"], f["y"], f["longueur"]) for f in ET.cas_actif(site)["filieres"]] == [tuple(x) for x in seconde["filieres"]])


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
    """La parité sur un échantillon, avec le module ``op`` à la place d'operations.py : True si tout concorde avec le gel."""
    for nom, etat in CAS[:60]:
        site = memo[nom]
        if "res" not in site:
            continue
        cas = ET.cas_actif(copy.deepcopy(etat))
        res = site["res"]
        plancher, _, _, _, index = ET.construire(etat, cas)
        if not (GEL.egal(f"2 · résumé · {nom}", a_l_ecran(op.resume_plancher(cas))) and GEL.egal(f"2 · total · {nom}", total_a_l_ecran(op, cas))):
            return False
        if not GEL.egal(f"2 · barres · {nom}", barres_lues(op, res)):
            return False
        for c in [c for c in cas["charges"] if c["type"] == "engin"]:
            vu = op.appuis_engin(cas, res, plancher, index, c["ref"])
            ref_ = OP.appuis_engin(cas, res, plancher, index, c["ref"])
            if js(vu) != js(ref_):
                return False
    # la proposition : celle que l'écran faisait (section 2, gelée), sur les premières notes non conformes
    for nom in PROPOSEES[:6]:
        etat = dict(CAS)[nom]
        cas = ET.cas_actif(copy.deepcopy(etat))
        res = memo[nom]["res"]
        plancher, _, _, _, index = ET.construire(etat, cas)
        try:
            if not GEL.egal(f"2 · proposition · {nom}", relu(prop_a_l_ecran(op.proposer_filiere(etat, copy.deepcopy(cas), res, plancher, index)))):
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
    # (28/12/2026 — la suite a TROUVÉ : depuis la relecture du 24/12, le texte de cette mutation n'existait plus dans operations.py ; elle
    #  passait au vert par l'AssertionError de ``module_mute``, sans rien altérer. Elle vise de nouveau la ligne qui porte la règle.)
    ("répartiteur : plateau seul pris en compte", '        libre = ref not in cas["repartiteurs"] or cas["repartiteurs"].get(ref, {}).get("type") == "plateau"\n',
     '        libre = ref not in cas["repartiteurs"]\n'),
]
for desc, ancien, neuf in MUTATIONS:
    if SOURCE_OP.count(ancien) != 1:    # une mutation dont le texte n'existe plus ne prouve rien : elle rougit, au lieu de passer par l'erreur
        chk(f"mutation « {desc} » : la parité rougit", False, "le texte à altérer n'existe plus une fois dans operations.py")
        continue
    try:
        mu = module_mute(ancien, neuf)
        rougit = not parite(mu)
    except Exception as e:  # noqa: BLE001 — une mutation qui casse le module rougit aussi
        rougit, desc = True, desc + f" ({type(e).__name__})"
    chk(f"mutation « {desc} » : la parité rougit", rougit)

conclure(chk, GEL, 793)
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
