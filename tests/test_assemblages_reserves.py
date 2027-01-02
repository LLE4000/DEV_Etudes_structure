# -*- coding: utf-8 -*-
"""Les RÉSERVES des six attaches articulées : ce que le calcul ne prouve pas se lit dans le statut, une fois, avec les mêmes
mots à l'écran, dans la note, au récapitulatif et dans les propositions (relecture indépendante du 24/12/2026 ;
docs/assemblages/ECARTS_ET_CORRECTIONS.md §10.4) — chacune par son état, ses bornes et la RELATION GÉNÉRALE qui l'aurait
trouvée, balayée sur les attaches qui l'ont.

RECALCULS DE RÉFÉRENCE (à la main ; γM0 = 1,00, γM2 = 1,25)

  1) L'âme porteuse sous NEd < 0. IPE 300 sur IPE 330 S355 (tw = 7,5 ; entre congés d = 330 − 2 × 11,5 − 2 × 18 = 271),
     plat 190 × 100 × 10, a = 6, NEd = −140 kN : 95,0 %, sans un mot. L'ordre de grandeur de ce qui manque, par la formule
     que le SCI P358 (Check 14) donne pour le chaînage, prise à fy/γM0 :
       Mpl = 355 × 7,5²/4 = 4,992 kN ; β1 = (10 + 2 × 6/0,7)/271 = 0,1001 ; η1 = 190/271 = 0,701
       8 × 4,992/(1 − 0,1001) × (0,701 + 1,5 × √0,8999) = 94,3 kN, pour 140 : ce n'est pas « Conforme »
  4) Une seule file sous NEd. Plat 220 × 110 × 10 sur l'aile d'un HEB 300, IPE 300 S355 (tw = 7,1), 3 × 1 M20 8.8, p1 = 70,
     e1 = 40, e2,b = 50, VEd = 10, NEd = ± 265 kN. MS = 10 × 60 = 600 kNmm ; Ip = 2 × 70² = 9 800 mm²
       Fz = 10/3 = 3,33 kN ; Fx = 265/3 + 600 × 70/9 800 = 92,62 kN ; Fv,Rd = 94,08 kN : 98,5 %
       âme portée : Fb,ver,Rd = 2,5 × 0,8106 × 470 × 20 × 7,1/1,25 = 108,2 kN ; le plafond du §3.6.1(10), dans le sens de NEd :
       1,5 × 470 × 20 × 7,1/1,25 = 80,09 kN ; √[(3,33/108,2)² + (92,62/80,09)²] = 115,7 %   (sans lui : 91,6 %)

Lancement : /usr/bin/python3.12 tests/test_assemblages_reserves.py (depuis la racine).
"""
import base64
import importlib
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

import pymupdf  # noqa: E402

from acier import rapport_projet as RP  # noqa: E402
from acier.assemblages import une_rangee as UR  # noqa: E402
from api_web import assemblages as A  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


SIX = ("plat_ame", "doubles_cornieres", "platine_about", "plat_ame_poteau", "doubles_cornieres_poteau", "platine_about_poteau")


def etat(cle, **v):
    """Une note d'un assemblage : ses valeurs par défaut et les saisies ``v`` ; ``visserie`` : le champ du cartouche."""
    vis = v.pop("visserie", None)
    e = {"version": 1, "assemblages": [A.nouvel_assemblage(cle)], "actif": 0, "note_taux": True}
    e["assemblages"][0]["values"].update(v)
    if vis is not None:
        e["assemblages"][0]["visserie"] = vis
    return e


def bilan(e):
    el = e["assemblages"][0]
    return A._bilan(A.CONFIGS[el["type"]], el)


def calcul(cle, **v):
    return bilan(etat(cle, **v))["R"]


def lu(html):
    """Le texte que l'œil lit d'un morceau d'écran (les indices accolés à leur symbole)."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html)).replace("&#x27;", "'").replace("&lt;", "<").replace("&gt;", ">")


def ecran(e):
    r = A.resultat(e)
    return lu(r["resultat"]), lu(r["volets"]), lu(r["donnees"])


def note(e, sans=False):
    """Tout ce que la note PDF imprime, sans les espaces (les retours à la ligne coupent les phrases)."""
    octets = base64.b64decode(A.telecharger(dict(e, note_taux=not sans), "note_pdf", {"nom": "essai"})["base64"])
    with pymupdf.open(stream=octets, filetype="pdf") as d:
        return re.sub(r"\s", "", "".join(p.get_text() for p in d))


def colle(t):
    return re.sub(r"\s", "", t)


# ================================================================================================ 1 · l'âme porteuse sous NEd
print("=== 1. L'âme porteuse sous NEd : la même réserve pour la traction et la compression ===")
E_PP, E_DP = A.CONFIGS["plat_ame_poteau"].E, A.CONFIGS["doubles_cornieres_poteau"].E
MOT = "âme porteuse sous NEd : flexion hors plan non vérifiée"
IPE330 = dict(profil_P="IPE 330", profil_S="IPE 300", d_nt=35.0, l_n=100.0, z_C=40.0, V_Ed=30.0, n1_u=3.0, p1_u=55.0, e1_u=40.0, hp_u=190.0,
              tp_u=10.0, a_w=6.0, e2b_u=45.0, bp_u=100.0)
AMES = {"plat_ame": (IPE330, 140.0, 95.0), "plat_ame_poteau": (dict(appui=E_PP.APPUI_AME, V_Ed=40.0), 300.0, 89.5),
        "doubles_cornieres": (dict(profil_P="IPE 400", profil_S="IPE 300", d_nt=40.0, V_Ed=40.0), 100.0, None),
        "doubles_cornieres_poteau": (dict(appui=E_DP.APPUI_AME, profil_P="HEB 300", profil_S="IPE 270", corn_u="L80x80x8", gA_u=45.0,
                                          LC_u=200.0, n1P_u=3.0, n1S_u=3.0, p1P_u=60.0, p1S_u=60.0, e1P_u=40.0, e1S_u=40.0, e2b_u=35.0,
                                          z_C=35.0, V_Ed=40.0, boulon_u="M16"), 120.0, None)}
fautes = []
for cle, (v, N, taux) in AMES.items():
    p, m, z = (bilan(etat(cle, **dict(v, N_Ed=x))) for x in (N, -N, 0.0))
    if not (p["statut"] == m["statut"] == "À vérifier" and z["statut"].startswith("Conforme")):
        fautes.append((cle, p["statut"], m["statut"], z["statut"]))
    if [MOT in b["R"].justifier for b in (p, m, z)] != [True, True, False] or MOT not in m["R"].a_verifier:
        fautes.append((cle, p["R"].justifier, m["R"].justifier, z["R"].justifier))
    if taux is not None and round(100 * m["taux"], 1) != taux:                      # le calcul ne change pas
        fautes.append((cle, m["taux"], taux))
chk("NEd de traction et de compression : « À vérifier — âme porteuse sous NEd : flexion hors plan non vérifiée », le même statut ; "
    "NEd = 0 : « Conforme » ; les taux ne changent pas (95,0 et 89,5 %) — les quatre attaches à une âme", not fautes, fautes[:3])

rng, fautes, vus = random.Random(24122026), [], [0, 0, 0, 0]
for _ in range(480):
    cle = rng.choice(list(AMES))
    v, N0, _t = AMES[cle]
    N = rng.choice([-1, 1]) * rng.choice([0.0, 0.1, 5.0, 40.0, 0.6 * N0, 1.4 * N0])
    v = dict(v, N_Ed=N, V_Ed=float(rng.choice([10, 30, 60])))
    if "poteau" in cle:
        E_ = A.CONFIGS[cle].E
        v.update(appui=rng.choice([E_.APPUI_AME, E_.APPUI_AME, E_.APPUI_AILE]), nat_N=rng.choice([E_.NAT_ELU, E_.NAT_TYING]))
    R = calcul(cle, **v)
    if R is None:
        continue
    chainage = bool(R.get("tying"))
    # le chaînage dans l'âme : le plat a sa formule (Check 14, ligne « ahP »), les cornières n'en ont pas
    attendu = N != 0 and ("poteau" not in cle or (R.ame and not (chainage and cle == "plat_ame_poteau")))
    avis = {a.id for a in R.alerts}
    vus[0 if not attendu else (1 if R.verified else 2)] += 1
    vus[3] += chainage
    if (MOT in R.justifier) != attendu or (attendu and R.verified and avis & {"NEd", "ame_hp"}) \
            or (attendu and not R.verified and "NEd" not in avis) or (not attendu and "NEd" in avis):
        fautes.append((cle, N, v.get("appui"), chainage, R.statut, sorted(avis)))
chk(f"relation générale : la réserve est là si et seulement si NEd charge une âme sans que rien ne la vérifie — les deux signes, "
    f"l'aile et l'âme, l'ELU et le chaînage ({sum(vus[:3])} états, {vus[1]} à vérifier) ; le statut la porte, ou l'avis d'une attache "
    f"non vérifiée ({vus[2]}), jamais les deux", not fautes and min(vus) >= 30, (vus, fautes[:3]))
fautes = []
for cle, (v, N, _t) in AMES.items():
    for x in (N, -N):
        e = etat(cle, **dict(v, N_Ed=x))
        res, _vol, _don = ecran(e)
        t = note(e)
        if res.count("flexion hors plan") != 1 or "À vérifier — " + MOT not in res:
            fautes.append((cle, x, "écran", res.count("flexion hors plan"), res[-400:]))
        if t.count(colle("à vérifier : " + MOT)) != 1 or t.count(colle("ASSEMBLAGE À VÉRIFIER : " + MOT)) != 1 or t.count(colle("hors plan")) != 2:
            fautes.append((cle, x, "note", t.count(colle("hors plan"))))
        if RP.etat_de(bilan(e)["R"]) != "av":
            fautes.append((cle, x, "récapitulatif", RP.etat_de(bilan(e)["R"])))
chk("aux deux signes, l'écran le dit une fois ; la note, dans le verdict de son bandeau et dans sa conclusion, nulle part ailleurs ; le "
    "récapitulatif : « à vérifier »", not fautes, fautes[:3])
fautes, nb = [], 0
for cle, (v, N, _t) in AMES.items():
    cfg = A.CONFIGS[cle]
    X = A.chercher_solutions(cfg, A.valeurs_normales(cfg, dict(etat(cle, **dict(v, N_Ed=-40.0, V_Ed=60.0))["assemblages"][0]["values"])))
    nb += len(X.solutions)
    fautes += [(cle, s.boulon, s.a_verifier) for s in X.solutions if MOT not in s.a_verifier or s.R.get("justifier_detail")]
    if not X.solutions:
        fautes.append((cle, "aucune solution"))
chk(f"prédimensionnement sous une compression : chaque solution proposée porte la réserve ({nb} solutions, quatre attaches)", not fautes, fautes[:3])

# ================================================================================================ 2 · la visserie à une rangée
print("=== 2. Une seule rangée : la note et son cartouche demandent la même visserie (§3.6.1(10)) ===")
MOT_R = "rondelles sous la tête et sous l'écrou"
UNE = {"plat_ame": dict(profil_P="IPE 500", profil_S="IPE 300", n1_u=1.0, n2_u="2", p2_u=60.0, e2b_u=40.0, e1_u=60.0, hp_u=120.0, bp_u=150.0,
                        tp_u=10.0, z_C=55.0, a_w=6.0, V_Ed=30.0),
       "plat_ame_poteau": dict(profil_S="IPE 300", n1_u=1.0, n2_u="2", p2_u=60.0, e2b_u=45.0, e1_u=60.0, hp_u=120.0, bp_u=160.0, tp_u=10.0,
                               V_Ed=30.0),
       "doubles_cornieres": dict(n1P_u=1.0, n1S_u=2.0, LC_u=130.0, V_Ed=20.0),
       "doubles_cornieres_poteau": dict(n1P_u=1.0, n1S_u=2.0, LC_u=130.0, V_Ed=20.0)}
AVIS_R = "Une rangée, un plan (§3.6.1(10)) : 2 rondelles par boulon"
textes = (("1 rondelle + 1 écrou", 1), ("2 rondelles + 1 écrou", 2), ("1 rondelle + 2 écrous (contre-écrou)", 1), ("2 × rondelles + écrou", 2),
          ("1 rondelle sous la tête + 1 rondelle sous l'écrou + 1 écrou", 2), ("une rondelle HR", 1), ("deux rondelles, un écrou", 2),
          ("rondelles et écrou HR", 2), ("Rondelle + écrou", 1), ("1 écrou", 0), ("2 rond. + 1 écrou", 2), ("", 0), ("3 rondelles", 3))
lus = [(t, UR.rondelles(t), n) for t, n in textes if UR.rondelles(t) != n]
chk(f"le nombre de rondelles d'une visserie saisie se lit dans ses mots ({len(textes)} écritures)", not lus, lus)
fautes, vus = [], 0
for cle, v in UNE.items():
    for vis, ecrite, dit in ((None, "2 rondelles + 1 écrou", ""), ("", "2 rondelles + 1 écrou", ""),
                             ("2 rondelles HV + 1 écrou", "2 rondelles HV + 1 écrou", ""),
                             ("1 rondelle + 2 écrous", "1 rondelle + 2 écrous", "La visserie saisie en compte 1"),
                             ("1 écrou frein", "1 écrou frein", "La visserie saisie n'en nomme aucune")):
        e = etat(cle, **(dict(v) if vis is None else dict(v, visserie=vis)))
        avant = dict(e["assemblages"][0])
        t, (res, _vol, _don) = note(e), ecran(e)
        # (26/12/2026, réunion de l'étape 5 — la suite SUIT : un champ de texte long est une zone qui se replie, « plus rien ne sort de sa
        #  boîte » (part E1b) ; la visserie se lit dans le corps du <textarea>, plus dans un attribut value)
        champ = re.search(r'<textarea data-chemin="visserie"[^>]*>([^<]*)</textarea>', A.resultat(e)["donnees"])
        vus += 1
        if colle("par boulon : " + ecrite) not in t or colle(MOT_R) not in t or champ is None or ecrite not in champ.groups():
            fautes.append((cle, vis, "cartouche ou champ", champ and champ.groups()))
        if (AVIS_R + " — " + dit in res, colle(AVIS_R) in t, AVIS_R in res) != ((True,) * 3 if dit else (False,) * 3):
            fautes.append((cle, vis, "avis", res[-300:]))
        if e["assemblages"][0] != avant:
            fautes.append((cle, vis, "la note enregistrée a changé"))
chk(f"à une rangée, la visserie par défaut s'écrit « 2 rondelles + 1 écrou » au cartouche de la note et dans son champ ; une visserie "
    f"saisie est gardée, et un avis le dit si elle compte moins de deux rondelles ({vus} notes, quatre attaches)", not fautes, fautes[:3])
fautes = []
for cle, v in UNE.items():                          # la note produite sans l'écran du site : le moteur ne connaît pas la visserie, la note dit l'avis
    cfg = A.CONFIGS[cle]
    N3 = importlib.import_module(cfg.E.__package__ + ".note_a3")
    for vis, dit in (("1 rondelle + 2 écrous", True), ("", False)):
        R = A.moteur(cfg, etat(cle, **v)["assemblages"][0]["values"])
        octets = N3.generer_note(R, {"visserie": vis})
        with pymupdf.open(stream=octets, filetype="pdf") as pdf:
            if (colle(AVIS_R) in colle(" ".join(p.get_text() for p in pdf))) != dit:
                fautes.append((cle, vis))
chk("… et la note produite sans l'écran du site le dit aussi (quatre attaches)", not fautes, fautes)
fautes, vus = [], [0, 0]
for cle, v in UNE.items():
    for k in ("n1_u",) if "plat" in cle else ("n1P_u", "n1S_u"):
        for n in (1.0, 2.0, 3.0):
            u = dict(v, V_Ed=20.0, **{k: n})
            if n > 1 and "plat" in cle:
                u.update(hp_u=60.0 * (n + 1), p1_u=60.0)
            if "cornieres" in cle:
                u.update(LC_u=max(130.0, 60.0 * n + 30.0))
            t = note(etat(cle, **u))
            regle, deux = colle(MOT_R) in t, colle("par boulon : 2 rondelles + 1 écrou") in t
            vus[regle] += 1
            if regle != deux or (not deux and colle("par boulon : 1 rondelle + 1 écrou") not in t):
                fautes.append((cle, k, n, regle, deux))
for cle, n1 in (("platine_about", 1.0), ("platine_about_poteau", 1.0)):               # l'âme soudée la tient : pas de plafond, une rondelle
    if colle("par boulon : 1 rondelle + 1 écrou") not in note(etat(cle, n1_u=n1, V_Ed=20.0)):
        fautes.append((cle, "platine à une rangée"))
chk(f"relation générale : la note demande deux rondelles dans son calcul si et seulement si son cartouche en commande deux "
    f"({vus[1]} notes avec la règle, {vus[0]} sans)", not fautes and min(vus) >= 4, (vus, fautes[:4]))

# ================================================================================================ 3 · les cornières toutes soudées
print("=== 3. Cornières soudées des deux côtés : aucun boulon, rien ne juge ce qui les décrirait ===")
S = "Soudée"
CORNIERES = ("doubles_cornieres", "doubles_cornieres_poteau")


def vue(e):
    """Ce qu'une attache dit : son statut, ses refus, ses avis, ses taux."""
    b = bilan(e)
    R = b["R"]
    return b["statut"], b["refus"], None if R is None else (R.statut, sorted(a.id for a in R.alerts), {c.key: c.eta for c in R.checks if c.active})


fautes, essais = [], 0
for cle in CORNIERES:
    E_ = A.CONFIGS[cle].E
    ref = vue(etat(cle, fix_P=S, fix_S=S, V_Ed=60.0))
    if ref[0] != "À vérifier" or "cornières soudées des deux côtés" not in ref[2][0]:
        fautes.append((cle, ref[:2]))
    champs = [f for g in E_.GROUPES if g["t"] == "Boulons" for f in g["f"]]
    for f in champs:
        for x in (f["o"] if f["t"] == "s" else (0.0, 0.6, 1.5, 18.0, 30.0, -5.0, float("nan"))):
            e = etat(cle, fix_P=S, fix_S=S, V_Ed=60.0, **{f["k"]: x})
            essais += 1
            if vue(e) != ref or f'data-chemin="v/{f["k"]}"' in A.resultat(e)["donnees"]:
                fautes.append((cle, f["k"], x, vue(e)[:2]))
    e = etat(cle, fix_P=S, fix_S=S, V_Ed=60.0, boulon_u="M20", d0_u=18.0, cat="C", mu_s=0.6, classe_boulon="4.6", trou="Surdimensionné")
    try:
        t = note(e)                                                       # (la note partait refusée : un d0 que l'écran ne montre pas)
    except ValueError as err:
        fautes.append((cle, "note refusée", str(err)[:160]))
        continue
    # (02/01/2027, la suite SUIT le tableau des données : les deux groupes se disent soudés, avec leur gorge)
    if any(colle(f"Groupe {g} soudé, a 5") not in t for g in "SP") or colle("trous Ø") in t or colle("par boulon") in t or colle("μ au-dessus") in t:
        fautes.append((cle, "note", colle("trous Ø") in t))
chk(f"aucune saisie de boulon n'y change rien : ni statut, ni taux, ni avis, ni refus, et l'écran n'en montre aucune ({essais} valeurs, deux "
    f"attaches) ; la note se fait et ne décrit aucun boulon", not fautes and essais >= 80, (essais, fautes[:3]))
fautes = []
for cle in CORNIERES:
    for v in ({"fix_P": S}, {"fix_S": S}, {}):                            # un groupe boulonné suffit : ses saisies sont jugées
        for k, x, dit in (("d0_u", 18.0, "refus"), ("mu_s", 0.6, "mu_haut"), ("classe_boulon", "4.6", "cat_cl"), ("trou", "Surdimensionné", "d0_manq")):
            s = vue(etat(cle, **dict(v, V_Ed=60.0, **dict({"cat": "C"} if k in ("mu_s", "classe_boulon") else {}, **{k: x}))))
            if (k not in dict(s[1])) if dit == "refus" else (dit not in s[2][1]):
                fautes.append((cle, v, k, s[:2]))
chk("un seul groupe boulonné : son trou, sa classe, μ sont jugés comme avant", not fautes, fautes[:3])
fautes, vus = [], 0
for cle in SIX:
    variantes = [{}, {"cat": "B"}] + ([{"fix_P": S}, {"fix_S": S}, {"fix_P": S, "fix_S": S}] if cle in CORNIERES else [])
    variantes += [{"appui": A.CONFIGS[cle].E.APPUI_AME}] if "poteau" in cle else []
    for v in variantes:
        for k, f in A.CONFIGS[cle].E.CHAMPS.items():
            if f["t"] == "n":
                for x in (-5.0, float("nan")):
                    e = etat(cle, **dict(v, **{k: x}))
                    refus = [q for q, _m in A.saisies_refusees(A.CONFIGS[cle], e["assemblages"][0]["values"])]
                    vus += len(refus)
                    fautes += [(cle, v, q, x) for q in refus if f'data-chemin="v/{q}"' not in A.arbre(e, None)]
chk(f"relation générale, six attaches : un champ refusé à l'ouverture d'une note est toujours un champ que l'écran montre ({vus} refus)",
    not fautes and vus >= 300, (vus, fautes[:4]))

# ================================================================================================ 4 · une seule file sous NEd
print("=== 4. Une seule file sous NEd (ELU) : le calcul ne change pas ; le statut dit quand le plafond ferait dépasser 100 % ===")
FILE = "une seule file sous NEd : 115,7 % avec le plafond du §3.6.1(10)"
TROIS = dict(profil_S="IPE 300", nuance_S="S355", n1_u=3.0, n2_u="1", p1_u=70.0, e1_u=40.0, hp_u=220.0, e2b_u=50.0, bp_u=110.0, tp_u=10.0, z_C=40.0,
             V_Ed=10.0)
PLATS = {"plat_ame_poteau": TROIS, "plat_ame": dict(TROIS, profil_P="IPE 500", d_nt=40.0, l_n=110.0, z_C=45.0)}
fautes = []
for cle, v in PLATS.items():
    for N in (265.0, -265.0):
        e = etat(cle, **dict(v, N_Ed=N))
        b = bilan(e)
        R = b["R"]
        if b["statut"] != "À vérifier" or R.justifier.count(FILE) != 1 or round(100 * b["taux"], 1) != 98.5 or RP.etat_de(R) != "av" \
                or (cle == "plat_ame_poteau" and round(100 * R.ck["pdS"].eta, 1) != 91.6):
            fautes.append((cle, N, b["statut"], R.justifier, b["taux"], R.ck["pdS"].eta))
        res, _vol, _don = ecran(e)
        t, nu = note(e), note(e, sans=True)
        if res.count(FILE) != 1 or t.count(colle(FILE)) != 2 or "%" in nu or nu.count(colle(
                "une seule file sous NEd : résistance dépassée avec le plafond du §3.6.1(10)")) != 2:
            fautes.append((cle, N, "écran, note, note sans les taux", res.count(FILE), t.count(colle(FILE)), "%" in nu))
chk("les deux plats d'âme, NEd = ± 265 kN : 98,5 % inchangé, « À vérifier — une seule file sous NEd : 115,7 % … » ; une fois à l'écran, au "
    "bandeau et à la conclusion de la note ; sans les taux, « résistance dépassée »", not fautes, fautes[:3])


def avec_plafond(R, n1):
    """La pression diamétrale du boulon le plus chargé d'un plat à UNE file, écrite à part du moteur (Tableau 3.4) : (le taux du calcul, le
    même avec 1,5·fu·d·t/γM2 dans le sens de NEd)."""
    d, d0, out = R.d_b, R.d_0, []
    for t, fu, e1, e2 in ((R.t_p, R.fu_L, min(R.e_1, R.e1bot), R.e2_p), (R.tw_S, R.fu_S, R.e1b_S, R.e2b)):
        f = fu * d * t / R.u.gamma_M2 / 1e3
        v = min([2.8 * e2 / d0 - 1.7, 2.5]) * min([e1 / 3 / d0, R.f_ub / fu, 1] + ([R.p_1 / 3 / d0 - 0.25] if n1 > 1 else [])) * f
        h = min([2.8 * e1 / d0 - 1.7, 2.5] + ([1.4 * R.p_1 / d0 - 1.7] if n1 > 1 else [])) * min(e2 / 3 / d0, R.f_ub / fu, 1) * f
        v = min(v, 1.5 * f) if n1 == 1 else v
        out.append((math.hypot(R.Fz_b / v, R.Fx_b / h), math.hypot(R.Fz_b / v, R.Fx_b / min(h, 1.5 * f))))
    return max(a for a, _b in out), max(b for _a, b in out)


rng, fautes, vus = random.Random(24122026), [], [0, 0, 0, 0]
for _ in range(500):
    cle = rng.choice(list(PLATS))
    n1, n2 = rng.choice([1, 2, 2, 3, 3]), rng.choice(["1", "1", "1", "2"])
    e1, p1 = 40.0, rng.choice([60.0, 70.0])
    v = dict(profil_S=rng.choice(["IPE 300", "IPE 330", "IPE 400"]), nuance_S=rng.choice(["S235", "S355", "S355"]), boulon_u=rng.choice(["M16", "M20", "M20"]),
             classe_boulon=rng.choice(["8.8", "10.9"]), n1_u=float(n1), n2_u=n2, p1_u=p1, p2_u=70.0, e1_u=e1, hp_u=2 * e1 + (n1 - 1) * p1, e2b_u=50.0,
             tp_u=rng.choice([10.0, 15.0]), a_w=8.0, z_C=45.0, V_Ed=float(rng.choice([2, 8])), bp_u=110.0 if n2 == "1" else 180.0)
    if cle == "plat_ame":
        v.update(profil_P="IPE 600", d_nt=45.0, l_n=120.0)
    R0 = calcul(cle, **v)                                                # (l'effort, en part du cisaillement des boulons)
    v["N_Ed"] = rng.choice([-1, 1]) * rng.choice([0.0, 0.3, 0.7, 0.85, 0.9, 0.95]) * R0.n_b * R0.Fv_Rd
    if cle == "plat_ame_poteau":
        v["nat_N"] = rng.choice([E_PP.NAT_ELU, E_PP.NAT_ELU, E_PP.NAT_TYING])
    R = calcul(cle, **v)
    dites = [x for x in R.justifier if "une seule file" in x]
    sans, avec = avec_plafond(R, n1) if n2 == "1" else (0, 0)
    attendu = n2 == "1" and v["N_Ed"] != 0 and not R.get("tying") and avec > 1
    vus[0 if not attendu else (1 if R.verified else 2)] += 1
    vus[3] += n2 == "1" and v["N_Ed"] != 0 and not attendu
    texte = f"une seule file sous NEd : {100 * max(avec, 1.001):.1f} % avec le plafond du §3.6.1(10)".replace(".", ",", 1)
    if dites != ([texte] if attendu else []) or any("une seule file" in a.msg + a.why for a in R.alerts):
        fautes.append((cle, v, dites, avec))
    if n2 == "1" and abs(max(R.ck["pdL"].eta, R.ck["pdS"].eta) - sans) > 1e-9:
        fautes.append((cle, v, "le calcul a pris le plafond", R.ck["pdL"].eta, R.ck["pdS"].eta, sans))
chk(f"relation générale : la raison est là si et seulement si une seule file, sous NEd à l'ELU, dépasserait 100 % avec le plafond — jamais "
    f"à deux files, à NEd = 0 ni en chaînage ({sum(vus[:3])} états ; {vus[1]} à vérifier, {vus[2]} non vérifiés de toute façon, {vus[3]} sous 100 %)",
    not fautes and min(vus) >= 25, (vus, fautes[:2]))
fautes = []
for cible, dit in ((1 - 1e-6, None), (1.0003, "100,1 %"), (1.0531, "105,3 %")):         # la borne, et jamais « 100,0 % » d'un dépassement
    fbv, plafond = 2.5 * (70 / 66 - 0.25) * 470 * 20 * 7.1 / 1.25 / 1e3, 1.5 * 470 * 20 * 7.1 / 1.25 / 1e3
    N = 3 * (plafond * math.sqrt(cible ** 2 - (10 / 3 / fbv) ** 2) - 600 * 70 / 9800)
    lues = [x for x in calcul("plat_ame_poteau", **dict(TROIS, N_Ed=N)).justifier if "une seule file" in x]
    if lues != ([f"une seule file sous NEd : {dit} avec le plafond du §3.6.1(10)"] if dit else []):
        fautes.append((cible, N, lues))
chk("la borne : à 99,9999 %, rien ; à 100,03 %, « 100,1 % »", not fautes, fautes)
fautes, nb = [], 0
for cle, v in PLATS.items():
    cfg = A.CONFIGS[cle]
    X = A.chercher_solutions(cfg, A.valeurs_normales(cfg, dict(etat(cle, **dict(v, N_Ed=265.0))["assemblages"][0]["values"])))
    nb += len(X.solutions)
    fautes += [(cle, s.boulon, s.a_verifier) for s in X.solutions if "une seule file" in s.a_verifier]
    fautes += [] if X.solutions else [(cle, "aucune solution")]
    fautes += [] if FILE in calcul(cle, **dict(v, N_Ed=265.0)).justifier_detail else [(cle, "la raison est marquée comme une donnée")]
chk(f"prédimensionnement : aucune solution proposée ne porte cette raison, elle tient au détail ({nb} solutions)", not fautes, fautes[:3])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
