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

Lancement : /usr/bin/python3.12 tests/test_assemblages_reserves.py (depuis la racine).
"""
import base64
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
IPE330 = dict(prof_P="IPE 330", prof_S="IPE 300", d_nt=35.0, l_n=100.0, z_C=40.0, V_Ed=30.0, n1_u=3.0, p1_u=55.0, e1_u=40.0, hp_u=190.0,
              tp_u=10.0, a_w=6.0, e2b_u=45.0, bp_u=100.0)
AMES = {"plat_ame": (IPE330, 140.0, 95.0), "plat_ame_poteau": (dict(appui=E_PP.APPUI_AME, V_Ed=40.0), 300.0, 89.5),
        "doubles_cornieres": (dict(prof_P="IPE 400", prof_S="IPE 300", d_nt=40.0, V_Ed=40.0), 100.0, None),
        "doubles_cornieres_poteau": (dict(appui=E_DP.APPUI_AME, prof_P="HEB 300", prof_S="IPE 270", corn_u="L80x80x8", gA_u=45.0,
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
UNE = {"plat_ame": dict(prof_P="IPE 500", prof_S="IPE 300", n1_u=1.0, n2_u="2", p2_u=60.0, e2b_u=40.0, e1_u=60.0, hp_u=120.0, bp_u=150.0,
                        tp_u=10.0, z_C=55.0, a_w=6.0, V_Ed=30.0),
       "plat_ame_poteau": dict(prof_S="IPE 300", n1_u=1.0, n2_u="2", p2_u=60.0, e2b_u=45.0, e1_u=60.0, hp_u=120.0, bp_u=160.0, tp_u=10.0,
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
        champ = re.search(r'data-chemin="visserie"[^>]*value="([^"]*)"|value="([^"]*)"[^>]*data-chemin="visserie"', A.resultat(e)["donnees"])
        vus += 1
        if colle("par boulon : " + ecrite) not in t or colle(MOT_R) not in t or champ is None or ecrite not in champ.groups():
            fautes.append((cle, vis, "cartouche ou champ", champ and champ.groups()))
        if (AVIS_R + " — " + dit in res, colle(AVIS_R) in t, AVIS_R in res) != ((True,) * 3 if dit else (False,) * 3):
            fautes.append((cle, vis, "avis", res[-300:]))
        if e["assemblages"][0] != avant:
            fautes.append((cle, vis, "la note enregistrée a changé"))
chk(f"à une rangée, la visserie par défaut s'écrit « 2 rondelles + 1 écrou » au cartouche de la note et dans son champ ; une visserie "
    f"saisie est gardée, et un avis le dit si elle compte moins de deux rondelles ({vus} notes, quatre attaches)", not fautes, fautes[:3])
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
    e = etat(cle, fix_P=S, fix_S=S, V_Ed=60.0, boulon_u="M20", d0_u=18.0, cat="C", mu_s=0.6, classe="4.6", trou="Surdimensionné")
    t = note(e)                                                           # (la note partait refusée : un d0 que l'écran ne montre pas)
    if colle("Cornières soudées") not in t or colle("trous Ø") in t or colle("par boulon") in t or colle("μ au-dessus") in t:
        fautes.append((cle, "note", colle("trous Ø") in t))
chk(f"aucune saisie de boulon n'y change rien : ni statut, ni taux, ni avis, ni refus, et l'écran n'en montre aucune ({essais} valeurs, deux "
    f"attaches) ; la note se fait et ne décrit aucun boulon", not fautes and essais >= 80, (essais, fautes[:3]))
fautes = []
for cle in CORNIERES:
    for v in ({"fix_P": S}, {"fix_S": S}, {}):                            # un groupe boulonné suffit : ses saisies sont jugées
        for k, x, dit in (("d0_u", 18.0, "refus"), ("mu_s", 0.6, "mu_haut"), ("classe", "4.6", "cat_cl"), ("trou", "Surdimensionné", "d0_manq")):
            s = vue(etat(cle, **dict(v, V_Ed=60.0, **dict({"cat": "C"} if k in ("mu_s", "classe") else {}, **{k: x}))))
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

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
