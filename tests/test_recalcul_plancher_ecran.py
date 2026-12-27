# -*- coding: utf-8 -*-
"""Charges sur plancher — les états, les positions admissibles, les répartiteurs et les saisies : corrections du recalcul du
24/12/2026 (docs/plancher/CHARGES_PLANCHER.md § 14).

Une section par constat. Chaque contrôle écrit dans son intitulé l'ANCIEN et le NOUVEAU résultat, sur l'état du constat ; la
section balaie ensuite la RELATION générale sur plusieurs états, et chacune ROUGIT si l'on retire la correction (mutations jouées
sur une copie du dépôt, une correction retirée à la fois). Les nombres attendus sont refaits ici à la main, dans la docstring du
contrôle, sans lire le moteur.

Lancement : python3 tests/test_recalcul_plancher_ecran.py (depuis la racine).
"""
import contextlib
import copy
import html
import json
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from plancher.charges import bibliotheque as BIB  # noqa: E402
from plancher.charges import etat as ET  # noqa: E402
from plancher.charges import note as NT  # noqa: E402
from plancher.charges import operations as OP  # noqa: E402
from plancher.charges import repartiteurs_bois as RB  # noqa: E402
from plancher.charges import verification as V  # noqa: E402
import api_web.plancher as W  # noqa: E402
import compositions_dessin as CD  # noqa: E402

OK, KO = [], []
E18 = " · Ergon 2018"


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + ("" if cond else f"   [{str(info)[:600]}]"))


def essai(nom, f):
    """Un contrôle dont le calcul peut lever : l'exception le fait rougir, sous son nom. ``f`` rend (condition, info)."""
    try:
        cond, info = f()
    except Exception as ex:  # noqa: BLE001
        cond, info = False, repr(ex)
    chk(nom, bool(cond), info)


@contextlib.contextmanager
def remplace(obj, nom, valeur):
    """``obj.nom`` remplacé le temps d'un contrôle, puis remis."""
    ancien = getattr(obj, nom)
    setattr(obj, nom, valeur)
    try:
        yield
    finally:
        setattr(obj, nom, ancien)


def pres(a, b, tol=1e-3):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def mot_et_taux(s, mot, taux) -> bool:
    """(25/12/2026, lot 3 — la suite SUIT) Ce que l'écran dit d'un verdict : le MOT dans la tête du résultat, son taux au survol du mot, et UNE
    ligne — celle qui gouverne, sous le filet bleu — qui porte ce taux écrit. Avant : « mot · taux » dans la bande d'un bloc."""
    tete = re.search(r'<span class="vd \w" title="([^"]*)"><i>.*?</i>([^<]+)</span>', s["resultat"], re.S)
    gov = [html.unescape(x) for x in re.findall(r'<div class="el vc gov"[^>]*><div class="l1">.*?<span class="pct \w"[^>]*>([^<]*)</span>', s["resultat"], re.S)]
    ecrit = f"{taux}\u00a0%"
    return bool(tete) and tete.group(2) == mot and html.unescape(tete.group(1)) == ecrit and gov == [ecrit]


def lu(h) -> str:
    """Ce que l'œil lit d'un fragment HTML : sans balises, les espaces réduits (insécables et fines comprises)."""
    t = re.sub(r"<style.*?</style>", " ", h, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)).replace("\u00a0", " ").replace("\u202f", " ")).strip()


def neuve():
    """Une note neuve où les tôles de la bibliothèque et la HEB 140 sont des fiches SANS MASSE, sous leur nom : le poids d'un répartiteur, une charge
    du plancher (CHARGES_PLANCHER.md § 13), n'entre pas dans les recalculs d'ici."""
    e = W.nouvel_etat()
    e["fiches"]["repartiteurs"] = [dict(d, masse=0.0) for n, d in ET.repartiteurs_disponibles(e).items() if d["type"] == "plateau" or n == "HEB 140"]
    return e


def note(*saisies):
    """Une note neuve et les saisies de l'écran ; une saisie refusée fait lever (l'état d'essai est faux)."""
    return W._faire(neuve(), *saisies)


def cas(e):
    return ET.cas_actif(e)


def calc(e):
    return W._calculer(e, cas(e)).get("res") or {}


def etancon(P, x, y, sem="150", k=0):
    return [(["charges", "+"], "ponctuel"), (["charges", k, "P"], P), (["charges", k, "x"], x), (["charges", k, "y"], y),
            (["charges", k, "a"], sem), (["charges", k, "b"], sem)]


def hourdis(L, typ):
    return [(["plancher", "L"], L), (["plancher", "hourdis", "type_cat"], typ + E18)]


# le M_cr du fabricant, au-dessus de tout moment d'ici : aucune charge ne fissure l'élément (la « zone fissurée » du § 13 a ses contrôles)
NON_FISSURE = (["plancher", "hourdis", "M_cr"], "999")
# dalle h 0,20, d 0,17, L 5 : M_adm = 64,0 kN·m/m, celui du béton (l'acier, A_s·f_yk/γ_s·0,9·d = 68,3, ne le règle pas)
DALLE20 = [(["plancher", "type"], "dalle"), (["plancher", "L"], "5"), (["plancher", "dalle", "As_inf"], "1340"), (["plancher", "dalle", "gamma_s"], "1,5")]


def tole(n, k=0):
    return (["appuis", k, "repartiteur"], f"plateau:Tôle acier S235 · {n}")


def pages(e) -> list:
    """Les pages de la note PDF (pymupdf), le texte de chacune d'un seul tenant."""
    import pymupdf  # noqa: E402 — la lecture du PDF par une suite
    pdf = NT.generer_note(e, cas(e), {"nom_projet": "Essai", "date": "24/12/2026", "indice": "A"})
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return [" ".join(pg.get_text().split()) for pg in doc]


# ------------------------------------------------------------------ « À vérifier » : une ligne non vérifiée qui empêche de conclure
print("\n=== À vérifier · une ligne non vérifiée qui empêche de conclure ===")
VRAI_HOURDIS = V._efforts_hourdis
MOTIF = "valeur du fournisseur à demander"


def avec_ligne(statut=V.NON_VERIFIE, **extra):
    """Le moteur, plus une ligne d'essai par élément H1 et H2 (sans taux)."""
    def f(h, patches, p, *a):
        els, vs, loc = VRAI_HOURDIS(h, patches, p, *a)
        return els, vs + [V._verif("tranchant", n, None, None, None, MOTIF, p, statut=statut, **extra) for n in ("H1", "H2")], loc
    return f


def a_verifier():
    """Note neuve (80 %, conforme) : deux lignes « non vérifiées » qui empêchent de conclure → le moteur les rend, l'écran dit
    « À vérifier » partout (verdict, bloc, pastille, résumé) et nomme le motif UNE fois ; la note ne dit pas « CONFORME »."""
    e = note()
    with remplace(V, "_efforts_hourdis", avec_ligne(a_verifier=True)):
        r, s = calc(e), W.resultat(e)
        n = NT.Calcul(e, cas(e))
        p1 = pages(e)[0]
    t = lu(s["resultat"])
    return (r["statut"] == "attention" and len(r["a_verifier"]) == 2 and s["resume"]["niveau"] == "v" and s["resume"]["statut"] == "À vérifier"
            and s["statut_html"] == "" and mot_et_taux(s, "À vérifier", 80) and "Conforme" not in t
            and t.count(f"À vérifier — H1, H2 : {MOTIF}.") == 1
            and NT.libelle_statut(n.res)[0] == "À VÉRIFIER" and "À VÉRIFIER" in p1 and "CONFORME" not in p1
            and f"À vérifier avant de conclure — H1, H2 : {MOTIF}." in p1 and "Le plancher porte les charges" not in p1,
            (r.get("statut"), s["resume"], t[:300], p1[:300]))


def simple_non_verifie():
    """La même ligne SANS ``a_verifier`` (une valeur à transcrire, comme avant) : rien ne change, « Conforme · 80 % »."""
    e = note()
    with remplace(V, "_efforts_hourdis", avec_ligne()):
        r, s = calc(e), W.resultat(e)
    return r["statut"] == "ok" and r["a_verifier"] == [] and s["resume"]["statut"] == "Conforme", (r.get("statut"), s["resume"])


def ordre_du_resume():
    """Le résumé de la NOTE prend le cas le plus défavorable : non conforme, puis à vérifier, puis le plus chargé ; de deux cas non conformes, le
    plus chargé, même si l'autre a aussi une ligne à vérifier (relecture du 24/12/2026 : 36 % passait devant 202 %). Le taux d'une note sans
    cas non conforme est celui de son cas le plus chargé (97), comme dans tous les modules (``commun.pire_niveau`` ; réunion du 24/12/2026, le
    contrôle SUIT : 60, le plus chargé des cas « à vérifier »)."""
    ok, av, nok, nok_av, pire = ({"statut": s, "taux_max": t, "a_verifier": a, "gouverne": {"famille": "flexion", "objet": "H1", "taux": t}}
                                 for s, t, a in (("attention", 0.97, []), ("attention", 0.50, [1]), ("nok", 0.29, []), ("nok", 0.36, [1]), ("nok", 2.02, [])))
    e = {"cas": [{"nom": n} for n in ("A", "B", "C")]}
    vus = [W.resume_note(e, rs)["statut"] for rs in ([ok, av], [ok, av, nok], [ok, ok])]
    taux = [W.resume_note(e, rs)["taux"] for rs in ([nok_av, pire], [pire, nok_av], [nok, nok_av], [ok, av, dict(av, taux_max=0.6)])]
    return vus == ["À vérifier", "Non conforme", "Conforme, attention"] and taux == [202, 202, 36, 97], (vus, taux)


essai("une ligne « a_verifier » : le cas n'est jamais « Conforme » (écran, résumé, note), le motif est nommé une fois", a_verifier)
essai("une ligne simplement « non vérifiée » (valeur à transcrire) garde « Conforme » et sa ligne", simple_non_verifie)
essai("le résumé d'une note de plusieurs cas : non conforme, puis à vérifier, puis le plus chargé", ordre_du_resume)

# ------------------------------------------------------------------ BOIS-05 et BOIS-04 · le balayage : ce qui est admissible, et où
print("\n=== 05 et 04 · balayage : une position admissible est conforme, et chaque zone est écrite ===")
NACELLE = "Nacelle ciseaux · gabarit"
PIED = "Étançon · semelle 150 × 150"
VERT, ROUGE, OCRE = "#86efac", "#fca5a5", "#fcd34d"


def engin(nom, P, L, typ, *plus):
    n = len(ET.gabarits(W.nouvel_etat())[nom]["appuis"])
    return note(*hourdis(L, typ), (["charges", "+engin"], nom), *[(["charges", 0, "P", j], P) for j in range(n)], *plus)


def balaye(e):
    return OP.balayage(e, cas(e), calc(e), "E1")["balayage"]


def zones_ecrites(phrase):
    """Les intervalles que la phrase ANNONCE admissibles : « de a à b m », « à a m » (avant « ; à vérifier : », qui nomme les autres)."""
    x, phrase = lambda s: float(s.replace(",", ".")), "" if phrase.startswith("Positions à vérifier ") else phrase.partition(" ; à vérifier : ")[0]  # noqa: E731
    return [(x(a), x(b)) for a, b in re.findall(r"de (\d+,\d+) à (\d+,\d+) m", phrase)] + [
        (x(a), x(a)) for a in re.findall(r"(?:: |, |et )à (\d+,\d+) m", phrase)]


def bandeau(e):
    """Les couleurs du bandeau de l'écran, de gauche à droite. (26/12/2026, réunion de l'étape 5 — la suite SUIT : le bandeau est composé pour
    chaque feuille (PC, tablette, téléphone — part E2b) ; ses couleurs se lisent dans UNE composition, et les trois disent la même chose.)"""
    s = next(v for v in W.resultat(e)["vues"] if v["cle"] == "balayage")["svg"].split("<p class")[0]
    peint = [re.findall(r'<rect [^>]*fill="(#86efac|#fca5a5|#fcd34d)"', c) for c in CD.compositions(CD.dessin(s)).values()]
    assert len(peint) == 3 and peint[0] == peint[1] == peint[2], [len(p) for p in peint]
    return peint[0], lu(s)


def taux_flexion(L, w, M_Rd, a, P):
    """max sur x de w·x·(L − x)/2 + le triangle de P en a, sur 1 mm, divisé par M_Rd."""
    xs = [k * 1e-3 for k in range(int(L * 1e3) + 1)]
    return max(w * x * (L - x) / 2 + (P * x * (L - a) / L if x <= a else P * a * (L - x) / L) for x in xs) / M_Rd


def b05():
    """Nacelle ciseaux 4 × 8 kN sans répartiteur, SP 320-11, L 7,2 : aucune p_adm au catalogue, chaque roue est « répartiteur
    exigé » (P-5) — 56 positions sur 56 non conformes, à 39 % au plus. La note l'écrit sous chaque roue (16/(0,15 × 0,10) = 1,07 N/mm²), à
    la place du taux ; elle y imprimait « nok », le mot du moteur."""
    e = engin(NACELLE, "8", "7,2", "SP 320-11")
    b, s = balaye(e), W.resultat(e)
    coul, _ = bandeau(e)
    t, (p1, p2) = lu(next(v for v in s["vues"] if v["cle"] == "balayage")["svg"]), pages(e)[:2]
    return (len(b["points"]) == 56 and b["x_admissibles"] == [] and max(p["taux"] for p in b["points"]) < 0.40
            and len(re.findall(r"membrure sous E1\.R\d 1,07 N/mm² répartiteur exigé", p1)) == 4 and not re.search(r"\bnok\b", p1 + p2)
            and "Aucune position admissible : répartiteur exigé." in t and "Aucune position admissible : répartiteur exigé." in p2
            and "Positions admissibles" not in t + p2 and set(coul) == {ROUGE} and len(coul) == 56
            and "Balayage" not in lu(s["resultat"]) and "un plateau ou une filière sous chaque appui (répartiteur exigé)" in lu(s["resultat"]),
            (b["x_admissibles"][:3], set(coul), t[-200:]))


def b04_etancon():
    """Étançon de 25 kN sur tôle 600 × 600, en y = 4,8 sur le joint H4 | H5 : la moitié par élément, 1,5 × 12,5 = 18,75 kN. SP 200-4X :
    M_Rd 51, w_Ed = 1,35 × 2,78 × 1,2 + 1,5 × 1,2 = 6,3036 kN/m. En a = 1,0 : l'effort tranchant s'annule en x = 3,6 − 18,75 × 1,0 /
    (7,2 × 6,3036) = 3,187 m, M = 40,31 + 10,45 = 50,76 ≤ 51 (99,5 %) ; en a = 1,1 : 51,81 (101,6 %) ; à mi-portée : 40,85 + 33,75 =
    74,60 (146 %). Donc deux zones, [0 ; 1,0] et, par symétrie, [6,2 ; 7,2]."""
    e = engin(PIED, "25", "7,2", "SP 200-4X", tole("600 × 600 × 20"))
    b, p2 = balaye(e), pages(e)[1]
    w, M = 1.35 * 2.78 * 1.2 + 1.5 * 1.2, lambda a: taux_flexion(7.2, 1.35 * 2.78 * 1.2 + 1.5 * 1.2, 51.0, a, 18.75)
    main = [round(k * 0.1, 1) for k in range(73) if M(k * 0.1) <= 1.0]
    attendu = "Positions admissibles du centre de l'engin : de 0,00 à 1,00 m et de 6,20 à 7,20 m par pas de 10 cm (22 positions sur 73)."
    t = lu(next(v for v in W.resultat(e)["vues"] if v["cle"] == "balayage")["svg"])
    return (b["zones"] == [[0.0, 1.0], [6.2, 7.2]] and pres(w, 6.3036, 1e-9) and pres(M(1.0), 0.9953) and pres(M(1.1), 1.0159) and pres(M(3.6), 1.4627)
            and main == [round(x, 1) for x in b["x_admissibles"]] and attendu in t and attendu in p2
            and all(pres(p["taux"], M(p["x"]), 1e-4) for p in b["points"][::6]), (b["zones"], main, t[-200:]))


def b04_nacelle():
    """Nacelle 4 × 8 kN sur tôles, SP 200-6X : [0,85 ; 1,15] et [6,05 ; 6,35], 142 % entre les deux."""
    e = engin(NACELLE, "8", "7,2", "SP 200-6X", tole("600 × 600 × 20"), (["appuis", 0, "idem"], "1"))
    b, coul = balaye(e), bandeau(e)[0]
    return (b["zones"] == [[0.85, 1.15], [6.05, 6.35]] and pres(max(p["taux"] for p in b["points"]), 1.42, 5e-3)
            and "de 0,85 à 1,15 m et de 6,05 à 6,35 m" in pages(e)[1] and coul == [VERT] * 4 + [ROUGE] * 48 + [VERT] * 4,
            (b["zones"], coul[:6]))


def b05_plaque():
    """Dalle L 5, h 0,20 m, k 2,5 ; un étançon de 25 kN sur la plaque livrée « déclarée rigide » : 51 positions, 42 % au plus, toutes « à vérifier »
    (la pression sous la plaque). « Aucune position admissible » était faux : rien n'y est non conforme (relecture du 24/12/2026)."""
    e = engin(PIED, "25", "5", "SP 200-6X", (["plancher", "type"], "dalle"), (["plancher", "dalle", "As_inf"], "2000"), (["plancher", "dalle", "gamma_s"], "1,5"),
              (["params", "k_flexion_heft240"], "2,5"), (["appuis", 0, "repartiteur"], "plateau:Plaque de grue composite · 1000 × 1000 · déclarée rigide"))
    b, dit = balaye(e), "Positions à vérifier du centre de l'engin : de 0,00 à 5,00 m par pas de 10 cm (51 positions sur 51) ; aucune n'est admissible telle quelle."
    t = lu(next(v for v in W.resultat(e)["vues"] if v["cle"] == "balayage")["svg"])
    return (b["zones"] == [] and len(b["points"]) == 51 and max(p["taux"] for p in b["points"]) < 0.45 and dit in t and dit in pages(e)[1]
            and "Aucune position" not in t, (b["zones_a_verifier"], t[-300:]))


def phrases():
    """Une, deux, trois zones ; une position seule ; rien, avec et sans répartiteur exigé ; des positions seulement à vérifier, ou en plus."""
    def f(z, n=9, exige=False, reserve=(), m=0):
        points = [{"a_verifier": k < m} for k in range(73)]
        return OP.legende_balayage({"zones": z, "x_admissibles": [0.0] * n, "points": points, "repartiteur_exige": exige, "zones_a_verifier": list(reserve)})
    vus = [f([[0.85, 6.35]]), f([[0.0, 1.0], [2.0, 2.0], [3.0, 4.5]]), f([[3.6, 3.6]], 1), f([], 0), f([], 0, True), f([], 0, False, [[3.0, 3.0]], 1), f([[0.0, 1.0]], 11, False, [[1.1, 1.3]], 3)]
    tete = "Positions admissibles du centre de l'engin : "
    return vus == [tete + "de 0,85 à 6,35 m par pas de 10 cm (9 positions sur 73).",
                   tete + "de 0,00 à 1,00 m, à 2,00 m et de 3,00 à 4,50 m par pas de 10 cm (9 positions sur 73).",
                   tete + "à 3,60 m par pas de 10 cm (1 position sur 73).",
                   "Aucune position admissible le long de la portée avec les charges et répartiteurs actuels.",
                   "Aucune position admissible : répartiteur exigé.",
                   "Positions à vérifier du centre de l'engin : à 3,00 m par pas de 10 cm (1 position sur 73) ; aucune n'est admissible telle quelle.",
                   tete + "de 0,00 à 1,00 m par pas de 10 cm (11 positions sur 73) ; à vérifier : de 1,10 à 1,30 m."], vus


def derniere_position():
    """MRT 2150 (pieds à ± 2,35 m), L 6,7 : la dernière position est 6,70 − 2,35 = 4,35 m, le pied SUR l'appui B. Le cumul des pas de
    0,10 m l'y posait à 6,700000000000001 m : refusée, « hors du plancher »."""
    e = engin("Télescopique rotatif (type MRT 2150) · levage sur stabilisateurs", "34", "6,7", "SP 400-11", tole("600 × 600 × 20"), (["appuis", 0, "idem"], "1"))
    b = balaye(e)
    return b["points"][-1]["x"] == 4.35 and b["points"][-1]["statut"] == "ok" and b["zones"] == [[2.35, 4.35]], (b["points"][-1], b["zones"])


def b04_filiere_partagee():
    """L'engin partage sa filière (HEB 140 en x 3,6, semelle ± 0,07 m) avec un étançon : la filière reste en place, l'engin ne peut être
    que dessus, en x 3,6 — les autres positions sont refusées, donc rouges, et la courbe du taux ne les traverse pas."""
    e = engin(PIED, "10", "7,2", "SP 265-8X", *[(c[0] if c[0][1] == "+" else ["charges", 1] + c[0][2:], c[1]) for c in etancon("10", "3,6", "5,4", k=1)],
              (["appuis", 0, "repartiteur"], "filiere:nouvelle"), (["filieres", 0, "porte", 1], True))
    b = balaye(e)
    coul, _ = bandeau(e)
    svg = next(v for v in W.resultat(e)["vues"] if v["cle"] == "balayage")["svg"].split("<p class")[0]
    points = [m.split() for m in re.findall(r'<polyline points="([^"]+)"', CD.pc(CD.dessin(svg)))]     # (la courbe d'UNE composition, celle du PC)
    return (b["zones"] == [[3.6, 3.6]] and {p["statut"] for p in b["points"]} == {"ok", "refus"}
            and coul.count(VERT) == 1 and coul.count(ROUGE) == 72 and [len(x) for x in points] == [1], (b["zones"], coul.count(VERT), points[:2]))


def b04_relation(n=60):
    """Sur ``n`` engins tirés au hasard (hourdis du catalogue, avec et sans tôles, avec et sans p_adm) : une position est dans une
    zone ANNONCÉE par la phrase si, et seulement si, le calcul direct de l'engin posé là est conforme et sans rien à vérifier —
    et la couleur du bandeau le dit de même."""
    rnd = random.Random(5)
    typs = [t[:-len(E18)] for t in ET.types_hourdis(W.nouvel_etat()) if t.endswith(E18)]
    engins, plusieurs, aucun, ko = list(ET.gabarits(W.nouvel_etat())), 0, 0, []
    for _ in range(n):
        plus = [tole(rnd.choice(["600 × 600 × 20", "800 × 800 × 20"])), (["appuis", 0, "idem"], "1")] if rnd.random() < 0.7 else []
        plus += [(["plancher", "hourdis", "p_loc_adm"], "0,7")] if rnd.random() < 0.4 else []
        e = engin(rnd.choice(engins), str(rnd.randint(5, 60)), str(round(rnd.uniform(5.5, 9), 1)).replace(".", ","), rnd.choice(typs), *plus)
        if calc(e).get("statut") == "refus":
            continue
        b, coul = balaye(e), bandeau(e)[0]
        zs = zones_ecrites(OP.legende_balayage(b))
        plusieurs, aucun = plusieurs + (len(zs) > 1), aucun + (not zs)
        for i, pt in enumerate(b["points"]):
            annonce = any(a - 0.006 <= pt["x"] <= c + 0.006 for a, c in zs)
            if i % 4 and annonce == pt["admissible"]:
                continue                                   # (le calcul direct une position sur quatre, et à chaque désaccord)
            c0 = cas(e)["charges"][0]
            avant, c0["x"] = c0["x"], pt["x"]
            r = calc(e)
            c0["x"] = avant
            conforme = r["statut"] in ("ok", "attention") and not r["a_verifier"] and r["taux_max"] <= 1.0
            if annonce != conforme or (coul[i] == VERT) != conforme:
                ko.append((cas(e)["plancher"]["hourdis"]["type_cat"], pt["x"], annonce, r["statut"], round(r["taux_max"], 3)))
    return not ko and plusieurs >= 3 and aucun >= 3, (plusieurs, aucun, ko[:3])


essai("05 · nacelle 4 × 8 kN sans répartiteur, SP 320-11 : avant « de 0,85 à 6,35 m (56 positions sur 56) », bandeau vert, conseil "
      "« Balayage : les positions admissibles » → après « Aucune position admissible : répartiteur exigé. », bandeau rouge, écran et note", b05)
essai("04 · étançon de 25 kN, SP 200-4X : avant « de 0,00 à 7,20 m (22 sur 73) », 146 % au milieu → après « de 0,00 à 1,00 m et de 6,20 "
      "à 7,20 m », à l'écran et dans la note ; les zones refaites à la main", b04_etancon)
essai("04 · nacelle 4 × 8 kN sur tôles, SP 200-6X : avant « de 0,85 à 6,35 m » → après « de 0,85 à 1,15 m et de 6,05 à 6,35 m » ; le "
      "bandeau vert sur ces deux zones seulement", b04_nacelle)
essai("04 · la phrase : une zone (les octets d'avant), trois zones, une position seule, aucune — et pourquoi —, des positions à vérifier", phrases)
essai("05 · une plaque rigide sans pression publiée, 42 % au plus : avant « Aucune position admissible » → après « Positions à vérifier », les 51", b05_plaque)
essai("04 · la dernière position d'un balayage, un pied sur l'appui B : avant refusée (arrondi de la machine, 20 positions sur 21) → après "
      "calculée", derniere_position)
essai("04 · une filière partagée avec une autre charge : les positions refusées sont rouges et la courbe du taux s'y coupe", b04_filiere_partagee)
essai("05 et 04 · 60 engins tirés : une position annoncée admissible est conforme au calcul direct, et réciproquement ; le bandeau de même",
      b04_relation)

# ------------------------------------------------------------------ BOIS-14 · les blocs « Appuis de E1 » et « Étançons »
print("\n=== 14 · un bloc d'appuis a l'état du pire de ses appuis ===")
MRT = "Télescopique rotatif (type MRT 2150) · levage sur stabilisateurs"


def blocs(e):
    """{titre : (son taux, sa couleur, le texte lu de ses lignes)} des blocs d'appuis de l'écran."""
    return {b[0]: (b[2], b[5], lu(b[1])) for b in W._blocs_appuis(e, cas(e), W._calculer(e, cas(e)))}


def b14_bord():
    """SP 200-5-2X, L 7,2, MRT 2150 en x 3,6, y 7,08 ; tôles 600 × 600 × 30. P1 et P2 (45 kN, x = 1,25 et 5,95 m) sont en y = 7,08 + 2,52 =
    9,60, le bord : leurs tôles ne chargent que H8. w_Ed = 6,3036 kN/m ; V = 6,3036 × 3,6 + 1,5 × 45 × (5,95 + 1,25)/7,2 = 22,69 + 67,5 =
    90,19 kN pour 96 → 94 % ; M = 40,85 + 1,5 × 45 × 1,25 = 125,2 kN·m pour 134 → 93 %."""
    e = engin(MRT, "5", "7,2", "SP 200-5-2X", NON_FISSURE, tole("600 × 600 × 30"), (["appuis", 0, "idem"], "1"))
    W._faire(e, (["charges", 0, "P", 0], "45"), (["charges", 0, "P", 1], "45"), (["charges", 0, "x"], "3,6"), (["charges", 0, "y"], "7,08"))
    t, niv, texte = blocs(e)["Appuis de E1"]
    main = (6.3036 * 3.6 + 1.5 * 45 * (5.95 + 1.25) / 7.2) / 96
    return (pres(t, main) and pres(main, 0.9395) and niv == "p" and texte.count("94 % porté par H8") == 2 and "—" not in texte
            and re.search(r"Appuis de E1 Conforme(?! ·)", lu(W.resultat(e)["resultat"])) is not None, (t, niv, texte))


def b14_repartiteur_exige():
    """Sans répartiteur sur SP 320-11 (pas de p_adm) : le verdict est « Non conforme, répartiteur exigé », les blocs aussi — la
    nacelle 4 × 8 kN à 29 %, un étançon de 60 kN à 52 % ; la ligne dit pourquoi, à la place du taux de l'élément."""
    vus = {}
    for titre, e, t in (("Appuis de E1", engin(NACELLE, "8", "7,2", "SP 320-11"), 0.295),
                        ("Étançons", note(*hourdis("7,2", "SP 320-11"), *etancon("60", "3,6", "4,2")), 0.519)):
        b, s = blocs(e)[titre], lu(W.resultat(e)["resultat"])
        vus[titre] = (pres(b[0], t, 5e-3) and b[1] == "r" and "répartiteur exigé porté par H4" in b[2] and "%" not in b[2]
                      and re.search(titre + r" Non conforme(?! ·)", s) is not None and "onforme ·" not in s, b)
    return all(v[0] for v in vus.values()), vus


def b14_effet_local():
    """p_adm du fabricant 1,2 N/mm² : l'étançon de 60 kN sur 150 × 150 presse 2,67 N/mm² → 222 % ; l'élément qui le porte est à 52 % : la
    ligne et le bloc prennent l'effet local, et le disent."""
    e = note(*hourdis("7,2", "SP 320-11"), (["plancher", "hourdis", "p_loc_adm"], "1,2"), *etancon("60", "3,6", "4,2"))
    t, niv, texte = blocs(e)["Étançons"]
    return pres(t, 60e3 / 150 ** 2 / 1.2) and niv == "r" and "222 % porté par H4 · effet local" in texte, (t, niv, texte)


def b14_reserve():
    """Une ligne « non vérifiée » qui empêche de conclure sur l'ÉLÉMENT (posée ici sur H1) : l'appui garde le taux de l'élément qui le porte, et
    son bloc dit « À vérifier »."""
    e = note(*hourdis("7,2", "SP 200-6X"), *etancon("5", "3,6", "0,6"), tole("600 × 600 × 20"))
    avant = blocs(e)["Étançons"]
    with remplace(V, "_efforts_hourdis", avec_ligne(a_verifier=True)):
        apres = blocs(e)["Étançons"]
    return avant[1] == "p" and apres == (avant[0], "v", avant[2]) and "porté par H1" in avant[2], (avant, apres)


def b14_relation(n=150):
    """Sur ``n`` états tirés (engins et étançons n'importe où, bords compris, avec ou sans tôle, filière, p_adm) : chaque pied a son élément,
    et la couleur du bloc est celle de la pire vérification que ses pieds sollicitent, relue sur les lignes du moteur ; un appui dont
    rien n'est plus grave garde le taux de l'élément qui le porte."""
    rnd, ordre, ko, vus = random.Random(14), "cpfvr", [], {}
    fr = lambda x: str(round(x, 2)).replace(".", ",")  # noqa: E731
    noms = [g for g in ET.gabarits(W.nouvel_etat())]
    for _ in range(n):
        typ, x, y = rnd.choice(["SP 200-6X", "SP 265-8X", "SP 320-11", "SP 200-4X"]), rnd.uniform(2.5, 4.7), rnd.choice([0.0, 9.6, rnd.uniform(0, 9.6)])
        plus = [NON_FISSURE] + ([(["plancher", "hourdis", "p_loc_adm"], fr(rnd.uniform(0.5, 3)))] if rnd.random() < 0.5 else [])
        rep = rnd.choice([None, "tôle", "filière"])
        if rnd.random() < 0.5:
            g = rnd.choice(noms)
            dy = max(abs(a["dy"]) for a in ET.gabarits(W.nouvel_etat())[g]["appuis"])
            y = min(max(y, dy), 9.6 - dy)
            e = engin(g, str(rnd.randint(3, 40)), "7,2", typ, *plus, (["charges", 0, "x"], fr(x)), (["charges", 0, "y"], fr(y)))
        else:
            e = note(*hourdis("7,2", typ), *plus, *etancon(str(rnd.randint(5, 90)), fr(x), fr(y)))
        W._faire(e, *([tole("600 × 600 × 20")] if rep == "tôle" else [(["appuis", 0, "repartiteur"], "filiere:nouvelle")] if rep == "filière" else []))
        r = calc(e)
        if r["statut"] == "refus":
            continue
        rps, fils = cas(e)["repartiteurs"], {f["id"]: f"{f['id']} · {f['nom']}" for f in cas(e)["filieres"]}
        for titre, (t, niv, texte) in blocs(e).items():
            pire = "c"
            for ref in [ref for ref in W._calculer(e, cas(e))["index"]["empreintes"] if (ref == "T1") == (titre == "Étançons")]:
                rp = rps.get(ref) or {}
                fil = fils.get(rp.get("id"))
                pts = [p for p in r["patches"] if (p["origine"] == fil if fil else p["ref"] == ref)]
                taux = [el["taux"] for p in pts for el in r["elements"] if min(el["y1"], p["y"] + p["b"] / 2) - max(el["y0"], p["y"] - p["b"] / 2) > 1e-9]
                les = [v for v in r["verifications"] if v["objet"] == fil or v["objet"].split(" sous ")[-1] in {p["ref"] for p in pts} | {ref}]
                nok = any(v["statut"] == "nok" for v in les) or max(taux) > 1
                taux += [v["taux"] for v in les if v["taux"] is not None]
                pire = max(pire, "r" if nok else "f" if max(taux) >= 0.95 else "p", key=ordre.index)
            vus[(titre, pire)] = vus.get((titre, pire), 0) + 1
            if niv != pire or "—" in texte or texte.count("porté par") != texte.count(" kN "):
                ko.append((typ, titre, niv, pire, texte[:120]))
    return not ko and len(vus) >= 5, (vus, ko[:3])


essai("14 · deux pieds sur le bord y = B : avant « — » sans élément ni taux, bloc « Conforme · 37 % » → après « porté par H8 », bloc 94 %", b14_bord)
essai("14 · sans répartiteur, SP 320-11 : avant « Conforme · 29 % » (nacelle) et « Conforme · 52 % » (étançon) à côté du verdict « Non conforme » → "
      "après « Non conforme · 29 % » et « Non conforme · 52 % », « répartiteur exigé » dans la ligne", b14_repartiteur_exige)
essai("14 · un effet local non conforme (222 %) sous un élément à 52 % : le bloc le dit", b14_effet_local)
essai("14 · une réserve sur l'élément porteur : le taux de l'appui reste, son bloc dit « À vérifier »", b14_reserve)
essai("14 · 150 états tirés, bords compris : chaque pied a son élément, le bloc a l'état de la pire vérification de ses pieds", b14_relation)

# ------------------------------------------------------------------ BOIS-06 · un répartiteur en bois : écrasement et cisaillement
print("\n=== 06 · un répartiteur en bois : l'écrasement sous la semelle et le cisaillement ===")
BOIS_CLASSE = {"Bois C24": (24.0, 4.0, 2.5, 1.25), "Azobé": (70.0, 5.0, 12.0, 1.0)}      # f_m,k, f_v,k, f_c,90,k (EN 338), k_c,90 (§6.1.5(3))


def fiche(typ, mat, f, A, B, t="75", E=None, nom="Répartiteur bois"):
    """Une fiche du formulaire « Nouvel élément de répartition »."""
    s = [(["note", "fiche_rep", "type"], typ), (["note", "fiche_rep", "nom"], nom), (["note", "fiche_rep", "materiau"], mat), (["note", "fiche_rep", "f"], f)]
    s += [(["note", "fiche_rep", "E"], E)] if E else []
    return s + [(["note", "fiche_rep", "A"], A), (["note", "fiche_rep", "B"], B), (["note", "fiche_rep", "t"], t), (["note", "fiche_rep", "enregistrer"], "1")]


def pose(lon, x, y, nom="Répartiteur bois", k=0):
    """Une filière sous l'appui ``k``, de la fiche ``nom``."""
    return [(["appuis", k, "repartiteur"], "filiere:nouvelle"), (["filieres", 0, "nom"], nom), (["filieres", 0, "longueur"], lon),
            (["filieres", 0, "x"], x), (["filieres", 0, "y"], y)]


def lignes_de(e, famille):
    """{critère : ligne} d'une famille du moteur (« » : la ligne sans critère)."""
    return {v.get("critere", ""): v for v in calc(e)["verifications"] if v["famille"] == famille}


def filiere_c24(mat="Bois C24", f="16,6"):
    return note(*fiche("filiere", mat, f, "100", "300", E="11000"), (["plancher", "hourdis", "n_elements"], "2"), *hourdis("6", "SP 400-7"),
                *etancon("80", "3", "0,75"), *pose("2,4", "3", "1,2"))


def b06_filiere():
    """C24 100 × 300 (f = 16,6 = 0,9 × 24/1,30), L 2,4 m sur H1 et H2, 80 kN en y 0,75, semelle 150. Réduction : 16,6/24 = 0,6917.
    Écrasement : l_ef = 150 + 2 × 30 = 210 ; 1,5 × 80 000/(100 × 210) = 5,714 N/mm² pour 1,25 × 0,6917 × 2,5 = 2,161 → 264 % (k_c,90 = 1,25 : la
    filière est posée sur le plancher, un appui continu, §6.1.5(3) ; le 1,5 des appuis discrets donnerait 220 %, mais il demande 2h entre
    la charge et l'appui). Cisaillement : deux ressorts en y 0,6 et 1,8, donc R1 = 80 × (1,8 − 0,75)/1,2 = 70 kN étalés sur 1,2 m ; à 0,3 m
    du bord de la semelle (y = 0,675 − 0,3), V = 70 × 0,375/1,2 = 21,875 kN ; 1,5 × 1,5 × 21 875/(0,67 × 100 × 300) = 2,449 pour 0,6917 × 4 =
    2,767 → 89 %."""
    e = filiere_c24()
    li, r, s, p1 = lignes_de(e, "filiere"), calc(e), W.resultat(e), pages(e)[0]
    ec, ci, t, fen = li["écrasement"], li["cisaillement"], lu(s["resultat"]), lu(s["volets"])
    return (pres(ec["E"], 5.7143) and pres(ec["R"], 2.1615) and pres(ec["taux"], 2.6437) and pres(ci["E"], 2.4487) and pres(ci["R"], 2.7667)
            and pres(ci["taux"], 0.8851) and pres(li[""]["taux"], 0.633, 2e-3) and r["statut"] == "nok" and pres(r["taux_max"], 2.6437)
            # (25/12/2026, lot 3 — la suite SUIT : le critère qui gouverne se lit sur la LIGNE de la filière, devant ce qu'elle compare ; le
            #  cadre qui le nommait au-dessus du tableau ne se redit plus)
            and mot_et_taux(s, "Non conforme", 264) and "Filières F1 Répartiteur bois +2 264 % écrasement : σ c,90,d = 5,71 N/mm² >" in t and "un autre élément pour la filière" in t
            and "1,5 × 80,00 × 10³/(100 × 210)" in fen and "1,5 × 1,5 × 21,88 × 10³/(0,67 × 100 × 300)" in fen
            and re.search(r"écrasement 5,71 N/mm² 2,16 N/mm² 264 %", p1) and re.search(r"cisaillement 2,45 N/mm² 2,77 N/mm² 89 %", p1),
            ({k: (v["E"], v["R"], v["taux"]) for k, v in li.items()}, t[:200]))


def b06_plateau():
    """Plateau C24 600 × 600 × 75, 60 kN, semelle 150 × 150 : 1,5 × 60 000/(150 × 210) = 2,857 N/mm² pour 2,161 → 132 %. Le choix se voit
    aussi dans le sélecteur de l'appui (le plateau n'y « tient » pas)."""
    e = note(*fiche("plateau", "Bois C24", "16,6", "600", "600"), (["plancher", "type"], "dalle"), (["plancher", "dalle", "h"], "0,3"),
             (["plancher", "dalle", "d"], "0,26"), (["plancher", "L"], "5"), (["plancher", "dalle", "As_inf"], "2600"), (["plancher", "dalle", "gamma_s"], "1,5"),
             (["params", "k_flexion_heft240"], "2,5"),
             *etancon("60", "2,5", "4,8"), (["appuis", 0, "repartiteur"], "plateau:Répartiteur bois"))
    s = W.resultat(e)
    ec, t = lignes_de(e, "plateau")["écrasement"], lu(s["resultat"])
    choix = re.search(r"Répartiteur bois.*?(\d+) %", lu(W.selecteur(e, "rep-0")))
    return (pres(ec["E"], 2.8571) and pres(ec["taux"], 1.3218) and calc(e)["statut"] == "nok" and mot_et_taux(s, "Non conforme", 132)
            and "un autre plateau sous l'appui" in t and choix and choix.group(1) == "132" and "sous T1 · écrasement 2,86 N/mm² 2,16 N/mm² 132 %" in pages(e)[0],
            (ec["E"], ec["taux"], t[:200], choix and choix.group(0)))


def b06_contacts():
    """l_ef (§6.1.5(1)) : 30 mm de chaque côté, sans dépasser le débord, la longueur du contact ni la moitié de l'espace jusqu'à la charge
    voisine ; k_c,90 ne vaut plus que 1 quand deux charges sont à moins de 2·h. C24 100 × 200, deux étançons de 20 kN, semelle 150 : au
    bout de la filière (débord 5 mm : 150 + 5 + 30), à 350 mm l'un de l'autre (< 400 : k = 1), puis à 450 mm (k = 1,25) ; à 40 mm : 150 + 30 + 20."""
    def deux(y1, y2):
        e = note(*fiche("filiere", "Bois C24", "16,6", "100", "200", E="11000"), *hourdis("6", "SP 400-7"), *etancon("20", "3", y1),
                 *etancon("20", "3", y2, k=1), *pose("3,6", "3", "4,2"), (["filieres", 0, "porte", 1], True))
        return lignes_de(e, "filiere")["écrasement"]
    vus = [deux("2,48", "4,8"), deux("4", "4,5"), deux("4", "4,6"), deux("4", "4,19")]
    attendu = [(1.5 * 20e3 / (100 * lef), kc * 2.5 * 16.6 / 24) for lef, kc in ((185, 1.25), (210, 1.0), (210, 1.25), (200, 1.0))]
    return all(pres(v["E"], E) and pres(v["R"], R) for v, (E, R) in zip(vus, attendu)), [(v["E"], v["R"], v["l_ef"], v["kc90"]) for v in vus]


def b06_deux_h():
    """L'espace de 2·h EXACTEMENT entre deux semelles (400 mm pour h 200 ; 450 pour h 225), la paire et sa filière glissées de 10 cm en 10 cm : k_c,90 =
    1,25 partout, 30 000/(100 × 210)/(1,25 × 0,6917 × 2,5) = 66,1 % (à l'arrondi de la machine, 1 ou 1,25 : 82,6 % ou 66,1 %)."""
    vus = {}
    for h, ent in (("200", 0.55), ("225", 0.60)):
        for k in range(12):
            y = 3 + 0.1 * k
            e = note(*fiche("filiere", "Bois C24", "16,6", "100", h, E="11000"), *hourdis("6", "SP 400-7"), *etancon("20", "3", f"{y:.2f}".replace(".", ",")),
                     *etancon("20", "3", f"{y + ent:.2f}".replace(".", ","), k=1), *pose("3,6", "3", f"{y + ent / 2:.3f}".replace(".", ",")), (["filieres", 0, "porte", 1], True))
            v = lignes_de(e, "filiere")["écrasement"]
            vus.setdefault((h, v["kc90"], round(100 * v["taux"], 1)), []).append(k)
    return {c: len(x) for c, x in vus.items()} == {("200", 1.25, 66.1): 12, ("225", 1.25, 66.1): 12}, {c: len(x) for c, x in vus.items()}


def b06_souleve():
    """Un élément qui se soulève ne pousse plus : la partie de droite et celle de gauche de la filière ne se compensent plus, V est la plus grande des
    deux. C24 100 × 300 × 3,60 m sur H2, H3, H4 (SP 200-4X, L 7,2), 10 kN à 0,10 m du bout, semelle 150 : H4 se soulève de 2,8 kN, H2 porte 11,4 et H3
    1,4. À 0,3 m du bord de la semelle (0,475 m du bout) : à droite, 0,725/1,2 × 11,4 + 1,4 = 8,3 kN ; à gauche, 10 − 0,475/1,2 × 11,4 = 5,5."""
    e = note(*fiche("filiere", "Bois C24", "16,6", "100", "300", E="11000"), *hourdis("7,2", "SP 200-4X"), *etancon("10", "3", "1,3"), *pose("3,6", "3", "3"))
    r, li = calc(e), lignes_de(e, "filiere")
    souleve = next(v["souleve"] for v in r["verifications"] if v.get("souleve"))
    R_ = {p["ref"].split("→")[1]: p["P"] for p in r["patches"]}
    droite, gauche = R_["H2"] * 0.725 / 1.2 + R_["H3"], 10 - R_["H2"] * 0.475 / 1.2
    tau = 1.5 * 1.5 * droite * 1e3 / (0.67 * 100 * 300)
    return (sorted(R_) == ["H2", "H3"] and souleve == ["H4"] and pres(droite, 8.27, 2e-3) and pres(gauche, 5.49, 2e-3) and pres(li["cisaillement"]["V"], droite, 1e-6)
            and pres(li["cisaillement"]["E"], tau, 1e-6), (R_, souleve, droite, gauche, li["cisaillement"]["V"]))


def b06_plateau_sans_classe():
    """Le même plateau de 600 × 600 × 75 sous 60 kN, saisi « Autre » (un chêne, un lamellé) ou OSB : 30 % en flexion, l'écrasement non vérifié, ni
    l'étalement en travers du fil (un C24 n'étale que de son épaisseur : BOIS-18). Le cas dit « À vérifier » et nomme le plateau, comme une filière du
    même matériau ; une plaque déclarée rigide garde sa seule ligne ; l'acier n'a rien."""
    d = [*DALLE20, (["plancher", "dalle", "h"], "0,3"), (["plancher", "dalle", "d"], "0,26"), (["plancher", "dalle", "As_inf"], "2600"), (["params", "k_flexion_heft240"], "2,5"),
         *etancon("60", "2,5", "4,8")]
    p, vus = "écrasement et étalement en travers du fil non vérifiés, matériau sans classe de résistance connue", {}
    for mat in ("Autre", "OSB", "S235"):
        e = note(*fiche("plateau", mat, "16,6" if mat != "S235" else "0", "600", "600"), *d, (["appuis", 0, "repartiteur"], "plateau:Répartiteur bois"))
        s = W.resultat(e)
        vus[mat] = (s["resume"]["statut"], f"À vérifier — Répartiteur bois sous T1 : {p}." in lu(s["resultat"]), p in pages(e)[0],
                    "Plateau Répartiteur bois sous T1 · écrasement — — — non vérifié" in lu(s["volets"]), len(lignes_de(e, "plateau")))
    rigide = note(*fiche_rigide(""), *d, (["appuis", 0, "repartiteur"], "plateau:Plaque fournisseur"))
    return (vus["Autre"] == vus["OSB"] == ("À vérifier", True, True, True, 2) and vus["S235"][1:] == (False, False, False, 1) and list(lignes_de(rigide, "plateau")) == [""]), vus


def b06_sans_classe():
    """Un matériau dont le module ne connaît pas la classe (OSB, « Autre ») : la filière reste à 63 % en flexion, le cas dit « À vérifier »
    et nomme ce qui manque, à l'écran et dans la note ; un acier n'a pas ces lignes."""
    e, p = filiere_c24("Autre"), "écrasement et cisaillement non vérifiés, matériau sans classe de résistance connue"
    s, p1 = W.resultat(e), pages(e)[0]
    acier = lignes_de(filiere_c24("S235", "0"), "filiere")
    partage = [sum(m in x for x in (OP.ACIERS_MATERIAU, tuple(BIB.CLASSES_BOIS), RB.SANS_CLASSE)) for m in OP.MATERIAUX]
    return (s["resume"]["statut"] == "À vérifier" and f"À vérifier — F1 · Répartiteur bois : {p}." in lu(s["resultat"]) and "À VÉRIFIER" in p1
            and p in p1 and calc(filiere_c24("OSB"))["a_verifier"] and list(acier) == [""] and partage == [1] * len(OP.MATERIAUX),
            (s["resume"], partage, list(acier)))


def b06_profil():
    """Une fiche qui se contredit, « Bois C24 » et la section d'une HEB 300 : 20 kN, 29 % en flexion ; l'écrasement et le cisaillement d'une pièce
    de bois n'y ont pas de sens, le cas n'est pas conforme sans eux. Le même profilé d'un autre acier (« Autre », f saisi) n'a pas la ligne."""
    vus = {}
    for mat in ("Bois C24", "Azobé", "OSB", "Autre"):
        champs = (("type", "filiere"), ("nom", "Poutre"), ("materiau", mat), ("f", "16,6"), ("E", "11000"), ("profil", "HEB 300"), ("enregistrer", "1"))
        e = note(*[(["note", "fiche_rep", k], v) for k, v in champs], *hourdis("7,2", "SP 265-6X"), NON_FISSURE, *etancon("20", "3,6", "4,2"),
                 *pose("3,6", "3,6", "4,2", "Poutre"))
        r = W.resultat(e)
        vus[mat] = (r["resume"]["statut"], "un profilé du catalogue n'est pas une pièce de bois. Où compléter" in lu(r["resultat"]))
    return vus == {**dict.fromkeys(("Bois C24", "Azobé", "OSB"), ("À vérifier", True)), "Autre": ("Conforme", False)}, vus


def b06_relation(n=120):
    """Sur ``n`` filières tirées (C24, azobé ; en travers et dans le sens porteur) : jamais une flexion seule, et les deux taux refaits sans
    lire le moteur — V par l'équilibre de la partie de filière à gauche de chaque section, au millimètre, hors de la zone à moins de
    h du bord de la semelle, les réactions du plancher étalées sur leur emprise."""
    rnd, ko, vus = random.Random(6), [], [0, 0]
    fr = lambda x: str(round(x, 2)).replace(".", ",")  # noqa: E731
    for _ in range(n):
        mat, (b, h), f = rnd.choice(["Bois C24", "Azobé"]), rnd.choice([(75, 225), (100, 200), (100, 300), (150, 150), (200, 200)]), rnd.choice([0.4, 0.55, 0.69])
        fmk, fvk, fck, kc = BOIS_CLASSE[mat]
        P, sem, travers, lon = rnd.choice([10, 25, 40, 60]), rnd.choice([150, 200, 300]), rnd.random() < 0.8, rnd.choice([2.4, 3.6])
        s = rnd.uniform(0.2, lon - 0.2)                               # l'abscisse de la charge le long de la filière
        x, y = (3.0, 1.2 + s) if travers else (1.2 + s, 4.2)
        e = note(*fiche("filiere", mat, fr(f * fmk), str(b), str(h), E="11000"), *hourdis("6", "SP 400-7"), *etancon(str(P), fr(x), fr(y), str(sem)),
                 *pose(fr(lon), "3" if travers else fr(1.2 + lon / 2), fr(1.2 + lon / 2) if travers else "4,2"),
                 *([] if travers else [(["filieres", 0, "orientation"], "x")]))
        r, li = calc(e), lignes_de(e, "filiere")
        if r["statut"] == "refus" or not {"écrasement", "cisaillement"} <= set(li):
            ko.append((mat, b, h, r.get("message"), list(li)))
            continue
        k = min(float(fr(f * fmk).replace(",", ".")) / fmk, 0.9 / 1.3)
        s = float(fr(y if travers else x).replace(",", ".")) - 1.2     # (la charge telle que saisie, au centimètre)
        c0, c1 = max(s - sem / 2e3, 0), min(s + sem / 2e3, lon)
        lef = (c1 - c0) * 1e3 + min(30, c0 * 1e3) + min(30, (lon - c1) * 1e3)
        ecr = 1.5 * P * 1e3 / (min(b, sem) * lef) / (kc * k * fck)
        part = lambda t, a, c: min(max((t - a) / (c - a), 0), 1)  # noqa: E731
        cle = ("y", "b") if travers else ("x", "a")
        reac = [(p[cle[0]] - p[cle[1]] / 2 - 1.2, p[cle[0]] + p[cle[1]] / 2 - 1.2, p["P"]) for p in r["patches"]]
        soul = abs(sum(R for _, _, R in reac) - P) > 1e-6            # (un élément soulevé : le modèle le dit, l'équilibre n'est plus celui-là)
        V = max((abs(sum(R * part(t, a, c) for a, c, R in reac) - P * part(t, c0, c1)) for t in [j * 1e-3 for j in range(int(lon * 1e3) + 1)]
                 if t < c0 - h / 1e3 or t > c1 + h / 1e3), default=0.0)
        cis = 1.5 * 1.5 * V * 1e3 / (0.67 * b * h) / (k * fvk)
        vus[0], vus[1] = vus[0] + (ecr > 1), vus[1] + (cis > 1)
        if not pres(li["écrasement"]["taux"], ecr) or (not soul and not pres(li["cisaillement"]["taux"], cis, 6e-3)):
            ko.append((mat, b, h, P, sem, round(s, 3), lon, travers, li["écrasement"]["taux"], ecr, li["cisaillement"]["taux"], cis))
    return not ko and min(vus) >= 5, (vus, len(ko), ko[:3])


essai("06 · filière C24 100 × 300, 80 kN sur 150 × 150 : avant « Conforme · 63 % », la flexion seule → après écrasement 264 %, cisaillement 89 %, non "
      "conforme ; l'écran, la fenêtre de calcul et la note", b06_filiere)
essai("06 · plateau C24 600 × 600 × 75, 60 kN : avant « Conforme · 30 % » → après écrasement 132 %, non conforme, et dans le sélecteur", b06_plateau)
essai("06 · la longueur de contact au bout d'une filière et entre deux charges voisines (30 mm, ou la moitié de l'espace), k_c,90 = 1 sous 2·h d'espace", b06_contacts)
essai("06 · 24 paires de semelles à 2·h exactement : avant 82,6 ou 66,1 % selon leur place → après 66,1 % partout", b06_deux_h)
essai("06 · le cisaillement d'une filière dont un élément se soulève : la plus grande des deux parties", b06_souleve)
essai("06 · une filière d'un matériau sans classe (OSB, Autre) : « À vérifier », jamais « Conforme » ; chaque matériau du menu a sa règle", b06_sans_classe)
essai("06 · une fiche en bois à qui l'on donne un profilé du catalogue : « À vérifier », jamais sa flexion seule", b06_profil)
essai("06 · 120 filières en bois tirées : jamais une flexion seule ; écrasement et cisaillement refaits par l'équilibre, au millimètre", b06_relation)

# ------------------------------------------------------------------ BOIS-09 · une plaque déclarée rigide sans pression publiée
print("\n=== 09 · une plaque « déclarée rigide » se prend avec la pression que son fournisseur publie ===")
PLAQUE = "Plaque de grue composite · 1000 × 1000 · déclarée rigide"
MOTIF_PLAQUE = "pression sous la plaque non vérifiée, valeur du fournisseur à renseigner"


def fiche_rigide(p, A="1000", B="1000", nom="Plaque fournisseur"):
    """La fiche d'une plaque déclarée rigide, par les deux champs du formulaire ; ``p`` vide : pression non renseignée."""
    return [(["note", "fiche_rep", "nom"], nom), (["note", "fiche_rep", "materiau"], "Autre"), (["note", "fiche_rep", "A"], A),
            (["note", "fiche_rep", "B"], B), (["note", "fiche_rep", "t"], "40"), (["note", "fiche_rep", "rigide_declare"], True),
            (["note", "fiche_rep", "p_adm_declare"], p), (["note", "fiche_rep", "enregistrer"], "1")]


def sous(rep, *plus):
    return note(*plus, (["appuis", 0, "repartiteur"], f"plateau:{rep}"))


def b09_livree():
    """La plaque livrée n'a pas de pression publiée. Dalle h 0,20, 40 kN : la flexion reste à 94 % (aire comptée entière, comme déclaré), mais
    le cas dit « À vérifier » et nomme la plaque, à l'écran et dans la note. Hourdis SPZ 500, 150 kN : elle n'est pas un répartiteur efficace
    (P-5) — « répartiteur exigé », comme sous la tôle qui ne travaille pas entière."""
    d, h = sous(PLAQUE, *DALLE20, *etancon("40", "2,5", "4,8")), sous(PLAQUE, *hourdis("5", "SPZ 500-14-2Y"), *etancon("150", "2,5", "4,2"))
    sd, sh, p1 = W.resultat(d), W.resultat(h), pages(d)[0]
    td = lu(sd["resultat"])
    return (sd["resume"] == {"taux": 94, "niveau": "v", "statut": "À vérifier", "gouvernant": sd["resume"]["gouvernant"]} and "Conforme" not in td
            and f"À vérifier — {PLAQUE} sous T1 : {MOTIF_PLAQUE}." in td and "sa pression admissible publiée" in td and "À VÉRIFIER" in p1
            and MOTIF_PLAQUE in p1 and "CONFORME" not in p1 and sh["resume"]["statut"] == "Non conforme" and "répartiteur exigé" in lu(sh["resultat"]),
            (sd["resume"], sh["resume"], td[:300], p1[-300:]))


def b09_saisie():
    """La même plaque, sa pression saisie dans une fiche : 150 kN sur 1,00 × 1,00 m pressent 0,150 N/mm² — 150 % de 0,10 (non conforme), 75 % de
    0,20 (conforme) ; sur la dalle, 40 kN : 0,040, 40 %, et la flexion gouverne à 94 %."""
    e10, e20 = (sous("Plaque fournisseur", *fiche_rigide(p), *hourdis("5", "SPZ 500-14-2Y"), *etancon("150", "2,5", "4,2")) for p in ("0,1", "0,2"))
    d = sous("Plaque fournisseur", *fiche_rigide("0,1"), *DALLE20, *etancon("40", "2,5", "4,8"))
    li = [next(v for v in calc(e)["verifications"] if v["famille"] == "plateau") for e in (e10, e20, d)]
    p2 = pages(e10)[1]
    return ([pres(v["taux"], t, 1e-9) for v, t in zip(li, (1.5, 0.75, 0.4))] == [True] * 3 and [W.resultat(e)["resume"]["statut"] for e in (e10, e20, d)]
            == ["Non conforme", "Conforme", "Conforme"] and "déclarée rigide, pression admissible 0,10 N/mm²" in p2, ([v["taux"] for v in li], p2[-600:]))


def b09_fichier():
    """Les deux champs : une pression négative est refusée ; la fiche relue d'un fichier garde ses valeurs ; un fichier d'avant (sans ces deux
    clés dans le brouillon) s'ouvre ; une pression écrite en texte est refusée à l'ouverture, nommée."""
    e = W._faire(W.nouvel_etat(), *fiche_rigide("0,15"))
    f, relue = e["fiches"]["repartiteurs"][0], W.normaliser(json.loads(json.dumps(e)))
    vieux = json.loads(json.dumps(e))
    for k in ("rigide_declare", "p_adm_declare"):
        del vieux["site"]["fiche_rep"][k]
    neg = W.modifier(note(), ["note", "fiche_rep", "p_adm_declare"], "-1")
    abc = json.loads(json.dumps(e))
    abc["fiches"]["repartiteurs"][0]["p_adm_declare"] = "abc"
    try:
        W.normaliser(abc)
        refus = ""
    except ValueError as ex:
        refus = str(ex)
    return ((f["rigide_declare"], f["p_adm_declare"], f["f"]) == (True, 0.15, None) and relue["fiches"]["repartiteurs"][0] == f and neg is not None
            and W.normaliser(vieux)["site"]["fiche_rep"]["rigide_declare"] is False and "pression admissible" in refus, (f, neg, refus))


def b09_relation(n=80):
    """Sur ``n`` plaques tirées (dimensions, charge, décalage, avec ou sans pression) : sans pression, jamais « conforme » et la ligne est
    là ; avec, le taux est P/(aire de la plaque symétrique autour de la charge)/p_adm."""
    rnd, ko = random.Random(9), []
    fr = lambda x, k=2: str(round(x, k)).replace(".", ",")  # noqa: E731
    for _ in range(n):
        A, B, P, p = rnd.randint(4, 12) * 100, rnd.randint(4, 12) * 100, rnd.randint(5, 200), rnd.choice(["", "", "0,05", "0,1", "0,4"])
        dx = rnd.choice([0, 0, 0.05, 0.1])
        fond = rnd.choice([DALLE20, hourdis("5", "SPZ 500-14-2Y")])
        e = note(*fiche_rigide(p, str(A), str(B)), *fond, *etancon(str(P), "2,5", "4,2"), (["appuis", 0, "repartiteur"], "plateau:Plaque fournisseur"),
                 *([(["appuis", 0, "dx"], fr(dx))] if dx else []))
        r = calc(e)
        li = [v for v in r["verifications"] if v["famille"] == "plateau"]
        t = P * 1e3 / ((A - 2e3 * dx) * B) / float(p.replace(",", ".")) if p else None
        bon = (len(li) == 1 and (li[0]["taux"] is None and li[0]["a_verifier"] and r["statut"] in ("attention", "nok") and r["a_verifier"] == li if t is None
                                 else pres(li[0]["taux"], t, 1e-9) and not r["a_verifier"] and (r["statut"] == "nok" or t <= 1)))
        if not bon:
            ko.append((A, B, P, p, dx, [(v["taux"], v["statut"]) for v in li], t, r["statut"]))
    return not ko, ko[:3]


essai("09 · la plaque livrée, sans pression publiée : avant « Conforme · 94 % » (dalle, 40 kN) et « Conforme · 36 % » (hourdis, 150 kN) → après « À vérifier · "
      "94 % », la plaque nommée, et « Non conforme, répartiteur exigé »", b09_livree)
essai("09 · la pression du fournisseur saisie dans une fiche : 0,10 N/mm² sous 150 kN → 150 %, non conforme ; 0,20 → 75 %, conforme", b09_saisie)
essai("09 · les deux champs de la fiche : bornes, relecture d'un fichier, fichier d'avant", b09_fichier)
essai("09 · 80 plaques déclarées rigides tirées : jamais conforme sans sa pression ; avec elle, le taux est P/(A·B)/p_adm", b09_relation)

essai("06 · un PLATEAU d'un matériau sans classe (« Autre », OSB) : avant « Conforme · 30 % » sans un mot (132 % en C24) → après « À vérifier », la ligne nommée",
      b06_plateau_sans_classe)

# ------------------------------------------------------------------ BOIS-13 · une charge dont l'axe sort du profilé
print("\n=== 13 · une charge dont l'axe sort de la semelle d'une filière est refusée ===")


def b13_etat():
    """SP 200-6X, L 7,2 : étançon 53 kN (semelle 300 × 300) en x 1,30 sur une HEB 140 en travers, puis poussé vers la mi-portée. La semelle du
    profilé va jusqu'à 0,07 m de son axe : x = 1,37 s'y pose encore, x = 1,38 et 1,52 n'y sont plus — avant, « Conforme, attention · 99 % » en
    1,52, où le plancher serait à 104 %. En 1,37 le plancher se juge SOUS la charge, comme si la filière y était : 100,7 %, non conforme (relecture du
    24/12/2026 : 99,1 %, le taux de l'axe du profilé). La fenêtre de la filière le dit : en x 1,35, à 50 mm de l'axe, sur 140 − 2 × 50 = 40 mm."""
    base = note(*hourdis("7,2", "SP 200-6X"), *etancon("53", "1,3", "4,2", "300"), (["appuis", 0, "repartiteur"], "filiere:nouvelle"))
    vus = {}
    for x in ("1,3", "1,37", "1,38", "1,52"):
        e = copy.deepcopy(base)
        W.modifier(e, ["charges", 0, "x"], x)
        vus[x] = calc(e)
    t = lu(W.resultat(e)["resultat"])
    dessous = copy.deepcopy(base)
    W._faire(dessous, (["charges", 0, "x"], "1,37"), (["filieres", 0, "x"], "1,37"))
    bord, dit = copy.deepcopy(base), "Charge à 50 mm de l'axe du profilé : les réactions sont posées sous elle, sur 40 mm de semelle."
    W.modifier(bord, ["charges", 0, "x"], "1,35")
    return ([vus[x]["statut"] for x in vus] == ["attention", "nok", "refus", "refus"] and pres(vus["1,3"]["taux_max"], 0.991, 2e-3)
            and pres(vus["1,37"]["taux_max"], 1.007, 2e-3) and pres(vus["1,37"]["taux_max"], calc(dessous)["taux_max"], 1e-9) and "hors de la filière « F1 · HEB 140 » (charge en x = 1,52 m, filière en "
            "x = 1,30 m)" in vus["1,52"]["message"] and "une filière ne suit pas la charge qu'on déplace" in t
            and dit in lu(W.resultat(bord)["volets"]) and "de l'axe du profilé" not in lu(W.resultat(base)["volets"]), ([(r["statut"], r["taux_max"]) for r in vus.values()], t[:300]))


def b13_relation(n=150):
    """Sur ``n`` charges tirées autour d'une filière, dans ses deux sens : acceptée si, et seulement si, son axe est sur la semelle du
    profilé (± b/2) et entre ses deux bouts."""
    rnd, ko, n_ref = random.Random(13), [], 0
    prof = {k: p["b"] / 1e3 for k, p in BIB.profils().items() if k in ("HEB 140", "IPE 200", "HEB 300", "HEA 160")}
    for _ in range(n):
        nom, travers, sem = rnd.choice(sorted(prof)), rnd.random() < 0.5, rnd.choice(["150", "300", "500"])
        d, s = round(rnd.uniform(-0.3, 0.3), 3), round(rnd.uniform(-1.5, 1.5), 3)       # l'écart en travers du profilé, puis le long
        d += 0.003 if abs(abs(d) - prof[nom] / 2) < 0.002 else 0.0                       # (jamais juste sur le bord : rien ne l'y porte)
        x, y = (3.0 + d, 4.2 + s) if travers else (3.0 + s, 4.2 + d)
        e = note(*hourdis("7,2", "SP 400-11"), *etancon("10", f"{x:.3f}".replace(".", ","), f"{y:.3f}".replace(".", ","), sem), *pose("2,4", "3", "4,2", nom),
                 *([] if travers else [(["filieres", 0, "orientation"], "x")]))
        r = calc(e)
        dessus = abs(d) <= prof[nom] / 2 + 1e-9 and abs(s) <= 1.2 + 1e-9
        n_ref += not dessus
        if (r["statut"] != "refus") != dessus or (not dessus and "hors de la filière" not in r["message"]):
            ko.append((nom, travers, sem, d, s, r["statut"], r["message"]))
    return not ko and 30 < n_ref < n - 30, (n_ref, ko[:3])


def b13_equilibre(n=60):
    """Sur ``n`` filières en travers (une ou deux charges, chacune à côté de l'axe du profilé, sur la semelle) : l'équilibre, Σ R = Σ P et Σ R·x = Σ P·x ;
    et chaque élément porte ce qu'il porterait sous la même filière posée à l'abscisse de la résultante. À côté de l'axe, la réaction ne presse que la
    partie de la semelle symétrique autour d'elle. (Des profilés sans masse : leur poids, lui, reste sous leur axe.)"""
    rnd, ko = random.Random(131), []
    prof = {k: BIB.profils()[k]["b"] / 1e3 for k in ("HEB 140", "HEB 300", "HEA 160")}
    for i in range(n):
        nom = rnd.choice(sorted(prof))
        ch = [(rnd.randint(10, 60), round(3 + rnd.uniform(-1, 1) * prof[nom] / 2, 3), y) for y in ((4.2,) if i % 2 else (3.6, 4.9))]
        s = [*hourdis("7,2", rnd.choice(["SP 265-6X", "SP 400-11"])), *[x for k, (P, x_, y) in enumerate(ch) for x in etancon(str(P), str(x_).replace(".", ","), str(y).replace(".", ","), k=k)],
             *pose("3,6", "3", "4,2", nom), *([] if i % 2 else [(["filieres", 0, "porte", 1], True)])]
        G = sum(P * x for P, x, _ in ch) / sum(P for P, _, _ in ch)
        e = note(*s)
        e["fiches"]["repartiteurs"] = [dict(ET.repartiteurs_disponibles(e)[nom], masse=0.0)]
        ici, bis = calc(e), copy.deepcopy(e)
        cas(bis)["filieres"][0]["x"] = G                             # (la filière sous la résultante, les charges sur son axe)
        for c in cas(bis)["charges"]:
            c["x"] = G
        la, pts = calc(bis), ici["patches"]
        leve = any(v.get("souleve") for v in ici["verifications"])
        if not (all(pres(p["x"], G, 1e-9) and pres(p["a"], prof[nom] - 2 * abs(G - 3), 1e-9) for p in pts) and (leve or pres(sum(p["P"] for p in pts), sum(P for P, _, _ in ch), 1e-9))
                and all(pres(a["M_max"], b["M_max"], 1e-3) and pres(a["V_max"], b["V_max"], 1e-3) for a, b in zip(ici["elements"], la["elements"]))):
            ko.append((nom, ch, G, [(p["x"], p["a"]) for p in pts][:2], [(a["M_max"], b["M_max"]) for a, b in zip(ici["elements"], la["elements"])][:4]))
    return not ko, ko[:2]


essai("13 · étançon de 53 kN poussé de 0,22 m hors de l'axe d'une HEB 140 : avant « Conforme, attention · 99 % », le taux figé → après refusé dès "
      "que son axe quitte la semelle (0,07 m), et où le régler ; juste sur le bord, avant 99,1 % → après 100,7 %, sous la charge", b13_etat)
essai("13 · 60 filières chargées à côté de leur axe : les réactions passent sous la résultante des charges", b13_equilibre)
essai("13 · 150 charges tirées autour d'une filière, dans les deux sens : acceptée si et seulement si son axe est sur le profilé", b13_relation)

# ------------------------------------------------------------------ BOIS-15 · l'effet, la résistance et le taux d'une ligne se tiennent
print("\n=== 15 · taux = effet / résistance, dans le moteur comme dans la note ===")
NB = r"(?<![\w,])(\d{1,3}(?: \d{3})*(?:,\d+)?)"


def quotients(page) -> list:
    """Les lignes chiffrées de la page 1 : (effet, résistance, taux) imprimés — le tableau des vérifications et celui des éléments."""
    x = lambda s: float(s.replace(" ", "").replace(",", "."))  # noqa: E731
    p = re.sub(r"HEB 140|\| H\d", "·", page)               # (les nombres d'un nom, devant une valeur)
    vus = [(a, r, t) for a, _, r, t in re.findall(NB + r" (kN·m/m|kN·m|kN/m|kN|N/mm²) " + NB + r" \2 (\d+) %", p)]
    for li in re.findall(r"\b[HB]\d+ " + NB + " " + NB + r" (\d+) % " + NB + " " + NB + r" (\d+) %", p):
        vus += [li[:3], li[3:]]
    return [(x(a), x(r), int(t), a, r) for a, r, t in vus]


def tenus(q) -> bool:
    """Le quotient des deux nombres imprimés redonne le taux imprimé, à leur arrondi près."""
    E, R, t, a, r = q
    d = lambda s: 0.5 * 10 ** -len(s.partition(",")[2])  # noqa: E731
    return abs(100 * E / R - t) <= 0.5 + 100 * E / R * (d(a) / max(E, 1e-9) + d(r) / R) + 1e-9


def b15_note():
    """Note d'exemple « hourdis » : la filière F1 porte M = 10,7 kN·m en service, γQ·M = 16,0 en calcul ; 16,0/50,7 = 32 %. Un étançon de 60 kN
    sur une HEB 140 : 25,1/50,7 = 49 %. Un étançon de 46,1 kN sur H4, annexe C 0:0,5 ; 1:0,25, joint 10 kN/m sur 2 m : le joint H3 | H4 passe
    0,25 × 46,1 = 11,5 kN en service, 17,3 en calcul ; 17,3/20,0 = 86 %."""
    ex = W.exemple("hourdis")
    sur_fil = note(*hourdis("7,2", "SP 265-6X"), *etancon("60", "3,6", "4,2"), *pose("3,6", "3,6", "4,2", "HEB 140"))
    e = note(*hourdis("7,2", "SP 265-6X"), (["plancher", "hourdis", "parts_annexe_C"], "0:0,5 ; 1:0,25"), (["params", "joint_adm_kN_m"], "10"),
             (["params", "joint_longueur_m"], "2"), *etancon("46,1", "3,6", "4,2"), tole("600 × 600 × 30"))
    p, q, f = pages(ex)[0], pages(e)[0], pages(sur_fil)[0]
    fil, joint = lignes_de(sur_fil, "filiere")[""], next(v for v in calc(e)["verifications"] if v["objet"] == "joint H3 | H4")
    qs = quotients(p) + quotients(q) + quotients(f)
    return (re.search(r"F1 · HEB 140 16,0 kN·m 50,7 kN·m 32 %", p) and re.search(r"F1 · HEB 140 25,1 kN·m 50,7 kN·m 49 %", f)
            and re.search(r"joint H3 \| H4 17,3 kN 20,0 kN 86 %", q) and pres(fil["E"], 1.5 * fil["E_service"], 1e-12) and pres(joint["E"], 1.5 * joint["E_service"], 1e-12)
            and pres(joint["E"], 1.5 * 0.25 * 46.1, 1e-9) and all(tenus(x) for x in qs) and len(quotients(q)) >= 18, (p[-700:], [x for x in qs if not tenus(x)]))


def b15_relation(n=120):
    """Sur ``n`` états tirés (hourdis de calcul et de service, dalles, plateaux, plaques rigides, filières d'acier et de bois, joints) : toute
    ligne chiffrée du moteur a taux = E/R ; dans la note d'un état sur douze, les nombres imprimés aussi."""
    rnd, ko, vues, lues = random.Random(15), [], {}, 0
    fr = lambda x: str(round(x, 2)).replace(".", ",")  # noqa: E731
    for i in range(n):
        s = [(["params", "gamma_Q"], rnd.choice(["1,5", "1,5", "1,35", "1"]))]
        if rnd.random() < 0.3:
            s += DALLE20 + [(["params", "k_flexion_heft240"], "2,5")]
        else:
            s += hourdis(fr(rnd.uniform(5, 8)), rnd.choice(["SP 265-6X", "SP 320-11", "SP 200-6X"])) + rnd.choice([[], [(["plancher", "hourdis", "p_loc_adm"], "1,2")]])
            s += rnd.choice([[], [(["plancher", "hourdis", "parts_annexe_C"], "0:0,5 ; 1:0,25"), (["params", "joint_adm_kN_m"], "10"), (["params", "joint_longueur_m"], "2")]])
        rep = rnd.choice(["sans", "tôle", "plaque", "acier", "bois"])
        s += fiche_rigide(fr(rnd.uniform(0.02, 0.5))) if rep == "plaque" else fiche("filiere", "Bois C24", "16,6", "100", "300", E="11000") if rep == "bois" else []
        s += etancon(str(rnd.randint(5, 90)), "2,5", "4,2")
        s += {"sans": [], "tôle": [tole("600 × 600 × 20")], "plaque": [(["appuis", 0, "repartiteur"], "plateau:Plaque fournisseur")],
              "acier": pose("3,6", "2,5", "4,2", "HEB 140"), "bois": pose("3,6", "2,5", "4,2")}[rep]
        e = note(*s)
        for v in calc(e)["verifications"]:
            if v["taux"] is not None and v["R"] is not None:
                k = (v["famille"], v.get("critere", ""))
                vues[k] = vues.get(k, 0) + 1
                if not pres(v["taux"], v["E"] / v["R"], 1e-9):
                    ko.append((k, v["objet"], v["E"], v["R"], v["taux"]))
        if i % 12 == 0:
            qs = quotients(pages(e)[0])
            lues += len(qs)
            ko += [("note", rep, *q) for q in qs if not tenus(q)]
    return not ko and len(vues) >= 8 and lues >= 100, (vues, lues, ko[:4])


essai("15 · la note d'exemple : avant « 10,7 kN·m · 50,7 kN·m · 32 % » (10,7/50,7 = 21 %) → après « 16,0 · 50,7 · 32 % » ; un joint, avant « 11,5 · 20 · "
      "86 % » → après « 17,3 · 20,0 · 86 % »", b15_note)
essai("15 · 120 états tirés : taux = E/R de toute ligne chiffrée du moteur, et des nombres imprimés dans la note", b15_relation)

# ------------------------------------------------------------------ BOIS-16 · deux pièces ne tiennent pas à la même place
print("\n=== 16 · deux filières, deux tôles ne tiennent pas à la même place ===")
MT = next(g for g in ET.gabarits(W.nouvel_etat()) if "MT 1840" in g and "déplacement" in g)


def rectangles(e) -> list:
    """Les pièces du cas posées sur le plancher, refaites depuis la SAISIE : (nom, x0, x1, y0, y1), mm près ; les semelles nues à part."""
    c, prof, dispo, out, nues = cas(e), BIB.profils(), ET.repartiteurs_disponibles(e), [], []
    for f in c["filieres"]:
        if any(rp.get("id") == f["id"] for rp in c["repartiteurs"].values()):
            b, L = prof[f["nom"]]["b"] / 2e3, f["longueur"] / 2
            dx, dy = (b, L) if f.get("orientation", "y") == "y" else (L, b)
            out.append((f["id"], f["x"] - dx, f["x"] + dx, f["y"] - dy, f["y"] + dy))
    for ref, em in W._calculer(e, c)["index"]["empreintes"].items():
        rp = c["repartiteurs"].get(ref) or {}
        if rp.get("type") != "filiere":
            d = dispo.get(rp.get("nom"), {})
            a, b, x, y = (d["A"] / 2e3, d["Bp"] / 2e3, em.x + rp.get("dx", 0), em.y + rp.get("dy", 0)) if d else (em.a / 2, em.b / 2, em.x, em.y)
            (out if d else nues).append((ref, x - a, x + a, y - b, y + b))
    return out, nues


def en_commun(e) -> list:
    """Les paires de pièces qui ont plus d'un millimètre en commun, une semelle nue comptant contre une pièce."""
    out, nues = rectangles(e)
    toutes = [(p, q) for i, p in enumerate(out) for q in out[i + 1:] + nues]
    return [(p[0], q[0]) for p, q in toutes if min(p[2], q[2]) - max(p[1], q[1]) > 1.001e-3 and min(p[4], q[4]) - max(p[3], q[3]) > 1.001e-3]


def b16_proposition():
    """MT 1840 en x 2,79, 4 × 80 kN, SPN 200-4-6x, L 6,5 : les roues d'un essieu sont à 1,95 m l'une de l'autre, une filière de 4,80 m sous chacune
    recouvrirait l'autre sur 2,85 m. Une filière par essieu, sous ses deux roues ; appliquée, elle ne donne aucun avis."""
    e = note(*hourdis("6,5", "SPN 200-4-6x"), (["charges", "+engin"], MT), *[(["charges", 0, "P", j], "80") for j in range(4)], (["charges", 0, "x"], "2,79"),
             (["proposition", "+"], "1"))
    p = cas(e)["site"]["proposition"]
    W._faire(e, (["proposition", "appliquer"], "1"))
    r = calc(e)
    return (len(p["filieres"]) == 2 and "sous E1.R1 + E1.R2, E1.R3 + E1.R4" in p["texte"] and r["statut"] == "attention" and pres(r["taux_max"], p["taux_max"], 1e-9)
            and en_commun(e) == [] and ET.avis(e, cas(e), W._calculer(e, cas(e))["index"]) == [], (p.get("texte"), r["statut"], en_commun(e)))


def b16_saisie():
    """Deux HEB 140 × 3,60 m saisies en x 3,60, y 4,2 et 5,4 : 2,40 m en commun ; deux tôles de 800 à 0,40 m : 0,40 m. L'avis les nomme, à l'écran et
    dans la note ; le calcul de chacune ne change pas. Bout à bout (y 3,0 et 6,6 ; tôles à 0,80 m), rien."""
    base = [*hourdis("7,2", "SP 265-8X"), *etancon("30", "3,6", "4,2"), *etancon("30", "3,6", "5,4", k=1)]
    f = note(*base, (["appuis", 0, "repartiteur"], "filiere:nouvelle"), (["appuis", 1, "repartiteur"], "filiere:nouvelle"))
    t = note(*base, (["charges", 1, "y"], "4,6"), tole("800 × 800 × 20"), tole("800 × 800 × 20", 1))
    loin = note(*base, (["charges", 1, "y"], "5"), tole("800 × 800 × 20"), tole("800 × 800 × 20", 1))
    bout = copy.deepcopy(f)
    W._faire(bout, (["filieres", 0, "y"], "3"), (["filieres", 1, "y"], "6,6"), (["charges", 0, "y"], "3"), (["charges", 1, "y"], "6,6"))
    a, b = lu(W.resultat(f)["resultat"]), lu(W.resultat(t)["resultat"])
    mot = "se recouvrent : deux pièces ne tiennent pas à la même place."
    return (f"F1 · HEB 140 et F2 · HEB 140 (0,14 × 2,40 m) {mot}" in a and "une seule filière sous ces appuis" in a and mot_et_taux(W.resultat(f), "Conforme", 81)
            and f"Tôle acier S235 · 800 × 800 × 20 sous T1 et T2 (0,80 × 0,40 m) {mot}" in b and mot in pages(f)[0] and mot in pages(t)[0]
            and mot not in lu(W.resultat(loin)["resultat"]) + lu(W.resultat(bout)["resultat"]), (a[:400], b[:400]))


def b16_relation(n=48):
    """Sur ``n`` cas tirés (engins et étançons surchargés, avec et sans tôles) : la proposition appliquée ne met jamais deux pièces au même endroit ;
    et l'avis est là si, et seulement si, deux rectangles refaits depuis la saisie se recouvrent."""
    rnd, ko, vus = random.Random(16), [], {"proposées": 0, "réunies": 0, "avis": 0, "sans avis": 0}
    fr = lambda x: str(round(x, 2)).replace(".", ",")  # noqa: E731
    noms = list(ET.gabarits(W.nouvel_etat()))
    for i in range(n):
        plus = [tole(rnd.choice(["600 × 600 × 20", "800 × 800 × 20"])), (["appuis", 0, "idem"], "1")] if rnd.random() < 0.5 else []
        if i % 8 == 1:                                                            # deux essieux, leurs roues à 1,95 m l'une de l'autre
            e = engin(MT, str(rnd.randint(70, 90)), "6,5", "SPN 200-4-6x", (["charges", 0, "x"], fr(rnd.uniform(2.6, 3))))
        elif i % 2:
            e = engin(rnd.choice(noms), str(rnd.randint(20, 90)), fr(rnd.uniform(6, 8)), rnd.choice(["SP 200-6X", "SP 265-8X", "SPN 200-4-6x"]), *plus)
        else:
            y = rnd.uniform(1.5, 6)
            e = note(*hourdis("7,2", "SP 265-6X"), *etancon(str(rnd.randint(30, 90)), "3,6", fr(y)), *etancon(str(rnd.randint(30, 90)), fr(3.6 + rnd.choice([0, 0, 0.1, 0.5])),
                                                                                                                    fr(y + rnd.uniform(0.3, 3.5)), k=1), *plus)
        if i % 4 == 0:                                                            # une saisie : une filière sous chacun des deux étançons
            W._faire(e, (["appuis", 0, "repartiteur"], "filiere:nouvelle"), (["appuis", 1, "repartiteur"], "filiere:nouvelle"))
        elif calc(e)["statut"] == "nok" and any(x["taux"] > 1 for x in calc(e)["elements"]):
            W._faire(e, (["proposition", "+"], "1"))
            p = cas(e)["site"]["proposition"]
            if p["trouve"]:
                vus["proposées"] += 1
                vus["réunies"] += any(" + " in g for g in p["texte"].split(","))
                avant = set(en_commun(e))
                W._faire(e, (["proposition", "appliquer"], "1"))
                if set(en_commun(e)) - avant or manque(e) != sorted(p.get("reste", [])):
                    ko.append(("proposée", p["texte"], en_commun(e), manque(e), p.get("reste")))
            elif any(t["taux_max"] is not None and t["taux_max"] <= 1 for t in p["essais"]):
                ko.append(("un essai tient, et la phrase dit « aucune »", min(t["taux_max"] or 9 for t in p["essais"])))
        dits = ET.avis_recouvrement(W._calculer(e, cas(e))["index"])
        vus["avis" if dits else "sans avis"] += 1
        if bool(dits) != bool(en_commun(e)):
            ko.append(("avis", dits, en_commun(e)))
    return not ko and vus["proposées"] >= 5 and vus["réunies"] >= 2 and vus["avis"] >= 5, (vus, ko[:3])


def b16_deja(n=40):
    """Une filière est déjà sous T1 ; la proposition faite pour T2, de 0,8 à 5,5 m plus loin, ne prend jamais sa place (elle la recouvrait dans 12
    propositions sur 16) : elle tient à côté, ou le texte nomme la filière qui l'a écartée."""
    rnd, ko, vus = random.Random(161), [], {"à côté": 0, "écartées": 0}
    fr = lambda x: str(round(x, 2)).replace(".", ",")  # noqa: E731
    for _ in range(n):
        y = rnd.uniform(1.8, 3)
        e = note(*hourdis("7,2", rnd.choice(["SP 265-6X", "SP 265-8X"])), *etancon(str(rnd.randint(10, 30)), "3,6", fr(y)),
                 *etancon(str(rnd.randint(40, 70)), fr(3.6 + rnd.choice([0, 0, 0.1])), fr(y + rnd.uniform(0.8, 5.5)), k=1),
                 (["appuis", 0, "repartiteur"], "filiere:nouvelle"), (["proposition", "+"], "1"))
        p, avant = cas(e)["site"]["proposition"], en_commun(e)
        dit = "sans recouvrir F1 · HEB 140 (" in lu(W.resultat(e)["resultat"])
        if p["trouve"]:
            W._faire(e, (["proposition", "appliquer"], "1"))
            vus["à côté"] += 1
        vus["écartées"] += dit
        if (p["trouve"] and set(en_commun(e)) - set(avant)) or dit != (not p["trouve"] and any(t.get("recouvre") for t in p["essais"])):
            ko.append((p.get("texte"), en_commun(e), dit))
    return not ko and min(vus.values()) >= 5, (vus, ko[:3])


def propose(e):
    """La proposition faite par le bouton, puis la note où elle est appliquée (None : rien de trouvé)."""
    W._faire(e, (["proposition", "+"], "1"))
    p = cas(e)["site"]["proposition"]
    if not p["trouve"]:
        return p, None
    f = copy.deepcopy(e)
    W._faire(f, (["proposition", "appliquer"], "1"))
    return p, f


def manque(e) -> list:
    """Les charges d'un cas non conforme dont la SEULE faute est un répartiteur exigé ; None s'il y a autre chose."""
    nok = [v for v in calc(e)["verifications"] if v["statut"] == "nok"]
    return sorted({v["objet"].split(" sous ")[-1] for v in nok}) if all(v["taux"] is None for v in nok) and calc(e)["statut"] != "refus" else None


def b16_reste():
    """SP 265-6X, L 7,2 : T1 40 kN en y 4,2 (107 % en flexion) et T2 3 kN en y 9,0, sans plateau. Une filière sous T1 le ramène sous 100 % ; T2 demande
    son répartiteur, avant comme après. La réponse était « Aucune filière du catalogue » (284 essais, le meilleur à 70 %) : elle en propose une, et dit
    ce qui reste. Une tôle sous T2, et le cas est conforme."""
    e = note(*hourdis("7,2", "SP 265-6X"), *etancon("40", "3,6", "4,2"), *etancon("3", "3,6", "9", k=1))
    p, f = propose(e)
    t = lu(W.resultat(e)["resultat"])
    bon = f is not None and manque(f) == ["T2"]
    W._faire(f, tole("600 × 600 × 20", 1))
    return (bon and p["reste"] == ["T2"] and p["taux_max"] <= 1 and "sous T1 → " in t and "Reste : répartiteur exigé sous T2." in t and "Aucune filière" not in t
            and calc(f)["statut"] in ("ok", "attention"), (p.get("texte"), t[-300:], calc(f).get("statut")))


def b16_a_cote():
    """Deux filières trop proches se rangent bout à bout. Dalle h 0,20, L 5, A_s 1 340 : T1 53,7 kN en y 2,50 et T2 22,7 en y 5,36 ; centrées, deux pièces
    de 3,00 m se recouvrent de 14 cm, une seule sous les deux ne suffit pas → écartées de 7 cm (y 2,43 et 5,43). Et à côté d'une filière déjà posée : SPN 200-4-6x, L 6,
    T1 23,6 kN en y 1,51 sur une HEB 140 de 3,60 m, T2 64,8 en y 4,08 : une filière de l'autre côté, sous T2 tout entier. « Aucune filière » dans les
    deux cas, avant."""
    d = note(*DALLE20, *etancon("53,7", "2,5", "2,5"), *etancon("22,7", "2,5", "5,36", k=1))
    h = note(*hourdis("6", "SPN 200-4-6x"), *etancon("23,6", "3", "1,51"), *etancon("64,8", "3", "4,08", k=1), (["appuis", 0, "repartiteur"], "filiere:nouvelle"))
    out = []
    for e, mot in ((d, "décalées pour ne rien recouvrir"), (h, "décalée pour ne rien recouvrir")):
        p, f = propose(e)
        t = lu(W.resultat(e)["resultat"])
        out.append((p["trouve"], f and calc(f)["statut"] in ("ok", "attention") and calc(f)["taux_max"] <= 1, f and en_commun(f) == [], mot in t, p.get("texte"),
                    [(x["y"], x["longueur"]) for x in p.get("filieres", [])]))
    (y1, l1), (y2, l2) = out[0][5]
    return all(all(o[:4]) for o in out) and l1 == l2 == 3.0 and pres(y1, 2.43, 1e-9) and pres(y2, 5.43, 1e-9), out


def b16_voisin():
    """T1 60 kN sur H4 (SP 265-6X, L 7,2) et T2 5 kN, sans défaut, en y 5,2, sur la place de la filière de 2,40 m (de 3,0 à 5,4) : la filière porte
    aussi T2, la proposition les nomme tous les deux, et rien ne se recouvre."""
    e = note(*hourdis("7,2", "SP 265-6X"), *etancon("60", "3,6", "4,2"), *etancon("5", "3,6", "5,2", k=1), tole("600 × 600 × 20", 1))
    p, f = propose(e)
    return p["trouve"] and "sous T1 + T2" in p["texte"] and en_commun(f) == [] and calc(f)["statut"] in ("ok", "attention"), (p.get("texte"), f and en_commun(f))


def b16_entiere():
    """Une filière glissée à côté d'une autre porte toute la semelle de son étançon, ou n'est pas proposée. SPN 200-4-6x, L 6 ; T1 10 kN en y 1,80 sur une
    HEB 140 de 3,60 m (F1, de 0 à 3,60) ; T2 20 kN, semelle 150. En y 3,66 la semelle commence à 3,585, encore sur F1 : aucune filière, et le texte nomme
    F1. En y 3,68 (3,605) : une filière de l'autre côté, qui commence à 3,60."""
    vus = {}
    for y in ("3,66", "3,68"):
        e = note(*hourdis("6", "SPN 200-4-6x"), *etancon("10", "3", "1,8"), *etancon("20", "3", y, k=1), (["appuis", 0, "repartiteur"], "filiere:nouvelle"))
        p, f = propose(e)
        vus[y] = (p["trouve"], "sans recouvrir F1 · HEB 140" in lu(W.resultat(e)["resultat"]), [round(x["y"] - x["longueur"] / 2, 3) for x in p.get("filieres", [])],
                  f and (en_commun(f), calc(f)["taux_max"] <= 1))
    return vus == {"3,66": (False, True, [], None), "3,68": (True, False, [3.6], ([], True))}, vus


def b16_voisin_glisse():
    """L'appui voisin, quand les filières se rangent bout à bout. Dalle h 0,20, L 5, A_s 1 340 : T1 53,7 kN en y 2,50 et T2 22,7 en y 5,20 à soulager, T3 2 kN,
    sans défaut, en y 6,78. Deux pièces de 4,00 m, de 0 à 4 et de 4 à 8 m : la seconde passe sous T3, elle le porte et la proposition le nomme."""
    e = note(*DALLE20, *etancon("53,7", "2,5", "2,5"), *etancon("22,7", "2,5", "5,2", k=1), *etancon("2", "2,5", "6,78", k=2))
    p, f = propose(e)
    return (p["trouve"] and "sous T1, T2 + T3, décalées" in p["texte"] and [(x["y"], x["longueur"]) for x in p["filieres"]] == [(2.0, 4.0), (6.0, 4.0)] and en_commun(f) == []
            and calc(f)["statut"] in ("ok", "attention") and calc(f)["taux_max"] <= 1, (p.get("texte"), f and en_commun(f)))


essai("16 · proposition sous un essieu : avant deux IPE 450 de 4,80 m superposées sur 2,85 m → après une filière sous les deux roues, 96 %", b16_proposition)
essai("16 · 40 cas où une filière est déjà posée : la proposition ne prend jamais sa place, et dit laquelle l'en empêche", b16_deja)
essai("16 · deux filières, ou deux tôles, saisies au même endroit : avant aucun mot → après un avis qui les nomme, à l'écran et dans la note", b16_saisie)
essai("16 · 48 cas tirés : une proposition appliquée tient (ce qui reste exigé ailleurs est nommé), ne superpose rien ; l'avis dit les emprises qui se recouvrent",
      b16_relation)
essai("16 · un répartiteur exigé sous un autre appui : avant « Aucune filière du catalogue » (284 essais, dont un à 70 %) → après une filière, et ce qui reste", b16_reste)
essai("16 · deux filières trop proches, ou une déjà posée : avant « Aucune filière » → après rangées bout à bout, ou à côté", b16_a_cote)
essai("16 · un appui voisin, sans défaut, sur la place de la filière proposée : elle le porte aussi", b16_voisin)
essai("16 · une filière rangée à côté d'une autre porte toute la semelle de son étançon, ou n'est pas proposée", b16_entiere)
essai("16 · un appui voisin sur la place d'une filière une fois rangée : elle le porte aussi", b16_voisin_glisse)

# ------------------------------------------------------------------ BOIS-17 · les bornes de φ, de k et de la part du tranchant
print("\n=== 17 · saisies : φ, k du Heft 240 et la part du tranchant ont leur borne, et le message dit pourquoi ===")
K = ["params", "k_flexion_heft240"]
PART = ["params", "part_tranchant_element"]
PARTS = ["plancher", "hourdis", "parts_annexe_C"]
PHI = ["note", "fiche_engin", "appuis", 0, "phi"]


def saisie(e, chemin, valeur):
    """(le message d'une saisie, la note est restée ce qu'elle était)."""
    avant = json.dumps(e, sort_keys=True)
    return W.modifier(e, list(chemin), valeur), json.dumps(e, sort_keys=True) == avant


def b17_bornes():
    """φ = 0,9, k = 2,6 (et 25, la virgule oubliée), part du tranchant 0,2 : refusés, la note intacte ; φ = 1, k = 2,5 et la part 0,5 : acceptés."""
    e = note()
    refuses = [(PHI, "0,9", "φ : au moins 1, il amplifie la charge (saisi : 0,9)"), (PHI, "0,1", "φ : au moins 1, il amplifie la charge (saisi : 0,1)"),
               (K, "2,6", "k (Heft 240) : au plus 2,5, celui d'une poutre sur deux appuis (saisi : 2,6)"),
               (K, "25", "k (Heft 240) : au plus 2,5, celui d'une poutre sur deux appuis (saisi : 25)"),
               (PART, "0,2", "Part du tranchant : au moins 0,5, sur l'élément chargé (saisi : 0,2)")]
    vus = [saisie(e, ch, v) for ch, v, _ in refuses]
    bons = [saisie(e, ch, v) for ch, v in ((PHI, "1"), (PHI, "1,4"), (K, "2,5"), (K, ""), (PART, "0,5"), (PART, "1"))]
    return vus == [(m, True) for _, _, m in refuses] and all(m is None for m, _ in bons), (vus, bons)


def b17_part_annexe_c():
    """Avec des parts de l'annexe C, la borne est celle de l'élément chargé : 0,4 pour « 0:0,4 ; 1:0,3 » (0,39 refusé). Elle se lit aussi quand ce
    sont les parts qu'on change : « 0:1 » n'est pas accepté tant que la part du tranchant est de 0,4."""
    e = note((PARTS, "0:0,4 ; 1:0,3"), (PART, "0,4"))
    vus = [saisie(e, PART, "0,39"), saisie(e, PARTS, "0:1"), saisie(e, PART, "1"), saisie(e, PARTS, "0:1")]
    return (vus[0] == ("Part du tranchant : au moins 0,4, la part de l'élément chargé dans l'annexe C (saisi : 0,39)", True)
            and vus[1] == ("Part du tranchant : au moins 1, la part de l'élément chargé dans l'annexe C (saisi : 0,4)", True)
            and vus[2][0] is None and vus[3][0] is None), vus


def b17_k():
    """Dalle h 0,20, d 0,17, L 5, étançon de 100 kN au milieu, semelle 150, k = 2,5 : b_m = 0,15 + 0,20 + 2,5 × 2,5 × (1 − 2,5/5) = 3,475 m ;
    en service, M = (5,0 + 1,0) × 25/8 + 100 × 5/4 / 3,475 = 18,75 + 35,97 = 54,7 kN·m/m, à 85 % du moment admissible. Avec 25, b_m était toute la
    dalle (9,60 m) et le taux passait à 59 %."""
    e = note(*DALLE20, *etancon("100", "2,5", "4,8"), (K, "2,5"))
    r = calc(e)
    f = next(v for v in r["verifications"] if v["famille"] == "flexion")
    M = (5.0 + 1.0) * 25 / 8 + 100 * 5 / 4 / (0.15 + 0.20 + 2.5 * 2.5 * 0.5)
    return pres(f["E"], M, 1e-6) and round(100 * r["taux_max"]) == 85 and saisie(e, K, "25")[0] is not None, (f["E"], M, r["taux_max"])


def b17_relation(n=80):
    """Parts et part du tranchant tirées, un étançon sur un élément du milieu, près de l'appui : la saisie passe si, et seulement si, la part est au
    moins celle de l'élément chargé (0,5 sans parts) ; et l'élément chargé porte alors plus de tranchant que chacun de ses voisins (à g près)."""
    rnd, ko, vus = random.Random(17), [], [0, 0]
    base = note(*hourdis("7,2", "SP 320-11"), *etancon("40", "0,5", "4,2"))
    for _ in range(n):
        e = copy.deepcopy(base)
        p0 = rnd.choice([None, 0.4, 0.5, 0.6, 0.8, 1.0])
        if p0 is not None:
            W._faire(e, (PARTS, f"0:{p0:g} ; 1:{(1 - p0) / 2:g}".replace(".", ",")))
        ptr = round(rnd.uniform(0, 1), 2)
        m, intacte = saisie(e, PART, str(ptr).replace(".", ","))
        vus[m is None] += 1
        if (m is None) != (ptr >= (p0 if p0 is not None else 0.5)) or (m and not intacte):
            ko.append((p0, ptr, m))
        elif m is None:
            V_ = {x["nom"]: x["V_max"] for x in calc(e)["elements"]}
            if V_["H4"] < max(V_["H3"], V_["H5"]) - 1e-9:
                ko.append((p0, ptr, V_["H4"], V_["H3"]))
    return not ko and min(vus) >= 15, (vus, ko[:4])


essai("17 · φ 0,9, k 2,6 et part du tranchant 0,2 : avant acceptés → après refusés, le motif dans le message ; φ 1, k 2,5, part 0,5 : acceptés", b17_bornes)
essai("17 · la part du tranchant : au moins celle de l'élément chargé dans l'annexe C, quand on change l'une ou l'autre", b17_part_annexe_c)
essai("17 · dalle L 5, 100 kN, k = 2,5 : 85 % refait à la main ; k = 25, avant 59 % → après refusé", b17_k)
essai("17 · 80 tirages : la part passe si et seulement si elle atteint sa borne ; l'élément chargé porte plus que ses voisins", b17_relation)

# ------------------------------------------------------------------ BOIS-19 · une note ouverte : les bornes de la saisie
print("\n=== 19 · ouvrir une note : une valeur que l'écran refuse ne donne aucun taux ===")
FAUTE = "À corriger avant le calcul : "


def rouverte(e, *ecrits):
    """La note enregistrée, ses valeurs réécrites DANS LE FICHIER (chemin depuis la note, valeur), rouverte."""
    f = json.loads(json.dumps(e))
    for ch, v in ecrits:
        d = f
        for c in ch[:-1]:
            d = d[c]
        d[ch[-1]] = v
    return W.normaliser(json.loads(json.dumps(f)))


def muette(n, message):
    """Une note à corriger : le message en rouge, aucun taux nulle part (écran, résumé, fenêtres, plan et coupe, sans leur légende des couleurs), la
    note PDF refusée avec le message."""
    s = W.resultat(n)
    t = lu(s["resultat"])
    ecrits = t + lu(s["volets"]) + " ".join(lu(v["svg"]) for v in s["vues"] if v["cle"] != "methode").replace("95–100 % > 100 %", "")
    try:
        W.telecharger(n, "note_pdf")
        pdf = "la note PDF est préparée"
    except ValueError as ex:
        pdf = str(ex)
    ok = (lu(W.C.symb_math(message)) in t and FAUTE in t and "Valeur à corriger" in t and not re.search(r"\d\s*%", ecrits) and s["resume"]["taux"] is None
          and s["resume"]["statut"] == "Calcul impossible" and {v["cle"] for v in s["vues"]} <= {"plan", "coupe", "methode"} and message in " ".join(pdf.replace("\u00a0", " ").replace("\u202f", " ").split()))
    return ok, (t[:300], s["resume"], pdf[:200])


def riche(t):
    """Une note saine de chaque type de plancher, avec une charge de chaque sorte, un plateau et une filière d'une fiche, un engin d'une fiche."""
    s = [(["plancher", "type"], t), *fiche("plateau", "Bois C24", "16,6", "400", "400", E="11000", nom="Tôle d'essai"),
         *fiche("filiere", "Bois C24", "16,6", "200", "240", E="11000", nom="Poutre d'essai"),
         (["note", "fiche_engin", "nom"], "Chariot"), *[(["note", "fiche_engin", "appuis", k, "P"], "2") for k in range(4)], (["note", "fiche_engin", "enregistrer"], "1")]
    if t == "hourdis":
        s += [*hourdis("7,2", "SP 320-11"), (["plancher", "hourdis", "chape", "oui"], True), (["plancher", "hourdis", "p_loc_adm"], "5"),
              (["plancher", "hourdis", "M_cr"], "100"), (["plancher", "hourdis", "I"], "0,002")]
    else:
        s += [(["plancher", "L"], "7,2"), (["plancher", t, "h"], "0,4"), (["plancher", t, "d"], "0,36"), (["plancher", t, "As_inf"], "3000"), (["plancher", t, "fck_t"], "25")]
    s += [(["params", "joint_adm_kN_m"], "20"), (["params", "joint_longueur_m"], "1"), (K, "2,5"), *etancon("6", "3", "4,2"), *etancon("6", "4", "6", k=1),
          (["appuis", 0, "repartiteur"], "plateau:Tôle d'essai"), *pose("2,4", "4", "6", "Poutre d'essai", k=1),
          (["charges", "+"], "lineaire"), (["charges", "+"], "surfacique"), (["charges", 3, "q"], "1"), (["charges", "+engin"], "Chariot"),
          (["charges", 4, "x"], "3,6"), (["charges", 4, "y"], "4,8"), (["charges", 4, "P", 0], "3")]
    return W._faire(W.nouvel_etat(), *s)


def champs_de(e):
    """Chaque valeur de la note que l'écran borne : (chemin dans le fichier, chemin de la saisie, le champ de la table)."""
    i, t, out = e["actif"], cas(e)["plancher"]["type"], []
    for ch, spec in W.CHAMPS.items():
        if ch[0] in ("plancher", "params") and (len(ch) == 2 or ch[1] == t):
            out.append((["cas", i, *ch], list(ch), spec))
    for k, c in enumerate(cas(e)["charges"]):
        out += [(["cas", i, "charges", k, x], ["charges", k, x], spec) for x, spec in W.CHAMPS_CHARGE[c["type"]].items()]
        if c["type"] == "engin":
            nom = ET.gabarits(e)[c["gabarit"]]["appuis"][0]["nom"]
            out.append((["cas", i, "charges", k, "P", nom], ["charges", k, "P", 0], W._champ_charge(c["ref"], nom)))
    out += [(["cas", i, "filieres", 0, x], ["filieres", 0, x], spec) for x, spec in W.CHAMPS_FIL.items()]
    out += [(["fiches", "engins", 0, "appuis", 0, x], ["note", "fiche_engin", "appuis", 0, x], spec) for x, spec in W.CHAMPS_APPUI_FICHE.items()]
    for k, d in enumerate(e["fiches"]["repartiteurs"]):
        cles = {"f": ["f"], "E": ["E"], "masse": ["masse"], "t": ["t"], "A": ["A"] if d["type"] == "plateau" else ["section", "b"],
                "B": ["Bp"] if d["type"] == "plateau" else ["section", "h"]}
        out += [(["fiches", "repartiteurs", k, *cles[x]], ["note", "fiche_rep", x], W.CHAMPS_FICHE_REP[x]) for x in cles if x != "t" or d["type"] == "plateau"]
    return [x for x in out if x[2]["sorte"] in ("nombre", "nul", "entier")]


def hors(spec):
    """Des valeurs hors du domaine du champ, dans son unité : sous le minimum, le minimum lui-même s'il est exclu, au-dessus du maximum."""
    out = []
    if spec["mini"] is not None:
        out += [spec["mini"] - 1] + ([spec["mini"]] if spec["strict"] and spec["sorte"] != "nul" else [])
    return out + ([spec["maxi"] + 1] if spec["maxi"] is not None else [])


def b19_tous_les_champs():
    """Sur une note saine de chaque type de plancher, chaque valeur que l'écran borne, mise hors de ses bornes DANS LE FICHIER : la note est refusée, ou
    elle s'ouvre avec le message de la saisie, et jamais avec un taux. La valeur corrigée par sa saisie rend le résultat de départ."""
    ko, vus = [], {"valeurs": 0, "refusées": 0, "à corriger": 0, "champs": 0}
    for t in ("hourdis", "dalle", "predalle"):
        e = riche(t)
        sain = calc(e)
        if sain.get("statut") not in ("ok", "attention", "nok") or W.hors_bornes(e, cas(e)):
            return False, (t, sain, W.hors_bornes(e, cas(e)))
        for ch, dit, spec in champs_de(e):
            if len(ko) > 2:                       # (sans la correction, une valeur absurde du fichier occupe plus de 10 Go : on s'arrête là)
                return False, (vus, ko)
            vus["champs"] += 1
            for x in hors(spec):
                vus["valeurs"] += 1
                m = saisie(copy.deepcopy(e), dit, str(x).replace(".", ","))[0]
                try:
                    n = rouverte(e, (ch, x / spec["ech"]))
                except ValueError as ex:
                    vus["refusées"] += 1
                    if not m or "au plus" not in str(ex) and "hors d" not in str(ex):
                        ko.append((t, ch, x, m, str(ex)))
                    continue
                vus["à corriger"] += 1
                ok, info = muette(n, re.sub(r"\s+", " ", (m or "?").replace("\u00a0", " ").replace("\u202f", " ")))
                if not ok:
                    ko.append((t, ch, x, m, info))
                if dit[0] == "note":
                    continue
                d = e
                for c in ch:
                    d = d[c]
                m = W.modifier(n, dit, None if d is None else str(d * spec["ech"]).replace(".", ","))
                if m or calc(n).get("taux_max") != sain["taux_max"]:
                    ko.append((t, ch, "corrigée", m, calc(n).get("taux_max"), sain["taux_max"]))
    return not ko and vus["à corriger"] > 100 and vus["champs"] > 90, (vus, len(ko), ko[:3])


def b19_etats():
    """γ_Q = 0,5 : 125 % devenait « Conforme · 67 % » ; d = 0,35 pour h = 0,20 : 146 % devenait 68 % ; −2 kN/m² de charges présentes ; L = −5 ;
    des parts dont la somme est 1,4 ; φ = 0,1 d'une fiche d'engin ; ce que l'écran ne montre pas (γ_c, φ d'un étançon)."""
    h = note(*hourdis("7,2", "SP 200-6X"), *etancon("40", "3,6", "4,8"), tole("600 × 600 × 30"))
    d = note(*DALLE20, *etancon("30", "2,5", "4,8", "300"))
    r = riche("hourdis")
    c = ["cas", 0]
    essais = [(h, [(c + ["params", "gamma_Q"], 0.5)], "γQ : au moins 1 (saisi : 0,5)"),
              (d, [(c + ["plancher", "dalle", "d"], 0.35)], "Hauteur utile d = 0,35 m : elle doit rester sous l'épaisseur h = 0,2 m"),
              (h, [(c + ["plancher", "q_presentes"], -2)], "Charges présentes : au moins 0 kN/m² (saisi : −2)"),
              (h, [(c + ["plancher", "L"], -5)], "Portée L : au moins 0,5 m (saisi : −5)"),
              (h, [(c + ["plancher", "hourdis", "parts_annexe_C"], {"0": 0.6, "1": 0.3, "2": 0.1})], "Parts annexe C : part 0 + 2 × (somme des voisins) = 1,4, il faut 1"),
              (r, [(["fiches", "engins", 0, "appuis", k, "phi"], 0.1) for k in (0, 1, 3)],
               "fiche « Chariot », P1, P2, P4, φ : au moins 1, il amplifie la charge (saisi : 0,1)"),
              (h, [(c + ["params", "gamma_c"], 0.5)], "γc : au moins 1 (saisi : 0,5)"),
              (h, [(c + ["charges", 0, "phi"], 0.5)], "T1, φ : au moins 1, il amplifie la charge (saisi : 0,5)"),
              (h, [(c + ["params", "gamma_Q"], 0.5), (c + ["charges", 0, "P"], -4)], "γQ : au moins 1 (saisi : 0,5) ; T1, Charge P : au moins 0 kN (saisi : −4).")]
    ko = [(m, info) for e, ecrits, m in essais for ok, info in [muette(rouverte(e, *ecrits), m)] if not ok]
    return not ko and round(100 * calc(h)["taux_max"]) == 125 and round(100 * calc(d)["taux_max"]) == 146, (len(ko), ko[:3])


def b19_ancien_fichier():
    """Un fichier JSON de l'écran d'origine (« Fichier → Ouvrir ») avec γ_Q = 0,5 : il s'ouvre, sans taux ; γ_Q corrigé, 125 %."""
    e = ET.nouvel_etat()
    h = note(*hourdis("7,2", "SP 200-6X"), *etancon("40", "3,6", "4,8"), tole("600 × 600 × 30"))
    e["cas"] = [{k: v for k, v in cas(h).items() if k != "site"}]
    e["fiches"] = copy.deepcopy(h["fiches"])
    e["cas"][0]["params"]["gamma_Q"] = 0.5
    n = W.nouvel_etat()
    m = W.modifier(n, ["note", "ouvrir"], {"nom": "ancien.json", "texte": json.dumps(ET.payload(e))})
    ok, info = muette(n, "γQ : au moins 1 (saisi : 0,5)")
    W._faire(n, (["params", "gamma_Q"], "1,5"))
    return m is None and ok and W.resultat(n)["resume"]["taux"] == 125, (m, info, W.resultat(n)["resume"])


def b19_deux_cas():
    """Deux cas, le second avec γ_Q = 0,5 : le premier garde son résultat à l'écran, le résumé de la NOTE n'a pas de taux."""
    h = note(*hourdis("7,2", "SP 200-6X"), *etancon("20", "3,6", "4,2"), tole("600 × 600 × 30"))
    W.gerer_elements(h, "dupliquer")
    W.gerer_elements(h, "activer", 0)
    n = rouverte(h, (["cas", 1, "params", "gamma_Q"], 0.5))
    s, s0 = W.resultat(n), W.resultat(h)
    # (25/12/2026 — la suite SUIT l'écran refait : le mot du cas ouvert est dans la tête, et la tête dit s'il REDIT le mot de la note,
    #  que le téléphone montre déjà dans sa barre. Note saine : le cas et la note sont « Non conforme », le mot redit. Second cas à
    #  corriger : la note devient « Calcul impossible », le mot du premier cas ne la redit plus — c'est la SEULE différence de l'écran.)
    redit, sans = '<div class="et-rp mot redit">', '<div class="et-rp mot">'
    return (s["resume"]["taux"] is None and s0["resume"]["taux"] is not None and redit in s0["resultat"] and sans in s["resultat"]
            and s["resultat"] == s0["resultat"].replace(redit, sans)), (s["resume"], s0["resume"])


def b19_saine():
    """Une note saine enregistrée puis rouverte : le même état, le même écran — les trois types de plancher, la note neuve ; un champ facultatif à 0
    dans le fichier se relit « non renseigné », comme à la saisie."""
    ko = []
    for e in (W.nouvel_etat(), *(riche(t) for t in ("hourdis", "dalle", "predalle"))):
        n = rouverte(e)
        if n != W.normaliser(e) or W.resultat(n) != W.resultat(e):
            ko.append((cas(e)["plancher"]["type"], W.resultat(n)["resume"]))
    e = riche("hourdis")
    zero = rouverte(e, *[(["cas", 0, "plancher", "hourdis", k], 0) for k in ("I", "M_cr", "p_loc_adm")], (["cas", 0, *K], 0))
    vide = copy.deepcopy(e)
    W._faire(vide, *[(["plancher", "hourdis", k], "") for k in ("I", "M_cr", "p_loc_adm")], (K, "0"))
    return not ko and cas(zero)["plancher"] == cas(vide)["plancher"] and W.resultat(zero)["resume"] == W.resultat(vide)["resume"], (ko, W.resultat(zero)["resume"])


essai("19 · γQ 0,5, avant 125 % → « Conforme · 67 % » ; d 0,35 sous h 0,20, avant 146 → 68 %… → après aucun taux, le message de la saisie", b19_etats)
essai("19 · chaque valeur que l'écran borne, hors borne dans le fichier, sur les trois planchers : jamais un taux ; corrigée, le résultat revient",
      b19_tous_les_champs)
essai("19 · un fichier de l'écran d'origine, γQ 0,5 : il s'ouvre, sans taux jusqu'à la correction", b19_ancien_fichier)
essai("19 · deux cas dont un à corriger : le résumé de la note n'a pas de taux", b19_deux_cas)
essai("19 · une note saine enregistrée puis rouverte rend le même écran ; un 0 facultatif se relit « non renseigné »", b19_saine)

# ------------------------------------------------------------------ BOIS-18 · un plateau en bois massif n'étale presque rien en travers du fil
print("\n=== 18 · plateau en bois massif : la bande c vaut au plus son épaisseur, dans les deux sens ===")


def dalle_sous_plateau(mat, f, A="800", B="800", t="80", P="30", sem="300"):
    """Dalle h 0,20, d 0,17, L 5 ; un étançon au milieu, sur un plateau de la fiche."""
    return note(*fiche("plateau", mat, f, A, B, t=t), *DALLE20, *etancon(P, "2,5", "4,8", sem), (["appuis", 0, "repartiteur"], "plateau:Répartiteur bois"))


def b18_etat():
    """Azobé 800 × 800 × 80, f 48, semelle 300, 30 kN. c ≤ t = 80 : 300 + 2 × 80 = 460 mm dans les deux sens (avant : 800). La dalle : b_m = t_y =
    0,46 + 0,20 = 0,66 m, M = (5,0 + 1,0) × 25/8 + 30 × 5/4/0,66 = 18,75 + 56,82 = 75,57 kN·m/m pour 64,0 : 118 % (avant, b_m = 1,00 : 88 %).
    La même tôle en acier travaille entière, comme avant. Le même bois saisi « Autre » : 800 × 800 mm comptés et 88 %, mais « À vérifier », l'étalement
    en travers du fil nommé (relecture du 24/12/2026 : « Conforme · 88 % », sans un mot)."""
    e, acier = dalle_sous_plateau("Azobé", "48"), dalle_sous_plateau("S235", "235")
    autre = W.resultat(dalle_sous_plateau("Autre", "48"))
    li, la, r, ra = lignes_de(e, "plateau")[""], lignes_de(acier, "plateau")[""], calc(e), calc(acier)
    f = next(v for v in r["verifications"] if v["famille"] == "flexion")
    M = 6.0 * 25 / 8 + 30 * 5 / 4 / 0.66
    t, fen, p1 = lu(W.resultat(e)["resultat"]), lu(W.resultat(e)["volets"]), pages(e)[0]
    return (pres(li["a_eff"], 460.0) and pres(li["b_eff"], 460.0) and pres(li["E"], 80.0) and li["complet"] is False and pres(f["E"], M, 1e-6)
            and round(100 * r["taux_max"]) == 118 and mot_et_taux(W.resultat(e), "Non conforme", 118) and "NON CONFORME" in p1
            and "min((800 − 300)/2 ; (800 − 300)/2 ; 80)" in fen and f"part efficace 33 % ; {V.BOIS_MASSIF}." in fen and V.BOIS_MASSIF in li["methode"]
            and pres(la["a_eff"], 800.0) and la["complet"] is True and round(100 * ra["taux_max"]) == 88
            and "bois massif" not in la["methode"] + lu(W.resultat(acier)["volets"])
            and (autre["resume"]["statut"], autre["resume"]["taux"]) == ("À vérifier", 88) and "étalement en travers du fil non vérifiés" in lu(autre["resultat"]), (autre["resume"], li["a_eff"], li["b_eff"], f["E"], M, r["taux_max"], ra["taux_max"], t[:200]))


def b18_madrier():
    """Un madrier C24 de 600 × 250 × 75 (les dimensions de celui de la bibliothèque) ne bouge pas : sous une semelle de 150, son petit côté borne c à
    50 mm. Sous 80 × 80, c = 75 (avant 85) : il ne travaille plus entier. Un plateau C24 de 600 × 600 × 75 sous 150 × 150 compte 300 × 300 mm : c'est tout
    ce que son épaisseur permet, un répartiteur efficace d'un hourdis du catalogue (P-5), comme le même de 300 × 300 (relecture du 24/12/2026 : « Non
    conforme, répartiteur exigé » avec le plateau dessous) ; une tôle que sa flexion limite, non."""
    def pose_sur(B, P, sem):
        return note(*fiche("plateau", "Bois C24", "16,6", "600", B), *hourdis("5", "SPZ 500-14-2Y"), *etancon(P, "2,5", "4,2", sem),
                    (["appuis", 0, "repartiteur"], "plateau:Répartiteur bois"))
    m = [lignes_de(pose_sur("250", "5", s), "plateau")[""] for s in ("150", "80")]
    e = pose_sur("600", "20", "150")
    li, s = lignes_de(e, "plateau")[""], W.resultat(e)
    mince = note(*hourdis("5", "SPZ 500-14-2Y"), *etancon("60", "2,5", "4,2"), *fiche("plateau", "S235", "235", "600", "600", t="10"), (["appuis", 0, "repartiteur"], "plateau:Répartiteur bois"))
    return (m[0]["complet"] and pres(m[0]["E"], 50.0) and not m[1]["complet"] and pres(m[1]["E"], 75.0) and pres(li["a_eff"], 300.0) and not li["complet"]
            and s["resume"]["statut"] == "Conforme" and "répartiteur exigé" not in lu(s["resultat"]) and "part efficace 25 %" in lu(s["volets"])
            and "répartiteur exigé" in lu(W.resultat(mince)["resultat"]), (m[0]["E"], m[1]["E"], li["a_eff"], s["resume"], W.resultat(mince)["resume"]))


def b18_plus_grand(n=40):
    """Agrandir un plateau, à épaisseur égale, n'aggrave jamais le jugement : bois et acier tirés, sur un hourdis du catalogue et sur une dalle, quatre
    tailles croissantes ; l'état et le taux ne montent pas. Et l'azobé de 800 × 800 × 80 du champ « Nom », sous 20 kN : le même jugement que scié à
    460 × 460, sur chacun des 53 hourdis."""
    rnd, ko, vus = random.Random(181), [], {"Conforme": 0, "Non conforme": 0}
    f_de, rang = {"Bois C24": "16,6", "Azobé": "48", "S235": "235"}, {"Conforme": 0, "Conforme, attention": 0, "À vérifier": 1, "Non conforme": 2}
    for i in range(n):
        mat, t, P, sem = rnd.choice(sorted(f_de)), rnd.choice([20, 40, 75, 100]), rnd.randint(4, 60), rnd.choice([100, 150, 300])
        fond = DALLE20 if i % 3 == 0 else hourdis("6", rnd.choice(["SP 320-11", "SPZ 500-14-2Y", "SP 400-7"]))
        avant = None
        for A in (300, 400, 600, 900):
            r = W.resultat(note(*fiche("plateau", mat, f_de[mat], str(A), str(A), t=str(t)), *fond, *etancon(str(P), "2,5", "4,2", str(sem)),
                                (["appuis", 0, "repartiteur"], "plateau:Répartiteur bois")))["resume"]
            ici = (rang[r["statut"]], r["taux"])
            vus[r["statut"]] = vus.get(r["statut"], 0) + 1
            if avant and mat != "S235" and (ici[0] > avant[0] or ici[1] > avant[1]) or avant and ici[1] > avant[1]:
                ko.append((mat, t, P, sem, A, avant, ici))
            avant = ici
    typs = [t[:-len(E18)] for t in ET.types_hourdis(W.nouvel_etat()) if t.endswith(E18)]
    for typ in typs:
        a, b = (W.resultat(note(*fiche("plateau", "Azobé", "48", A, A, t="80"), *hourdis("6", typ), *etancon("20", "3", "4,2", "300"),
                                (["appuis", 0, "repartiteur"], "plateau:Répartiteur bois")))["resume"] for A in ("460", "800"))
        if a != b:
            ko.append((typ, a, b))
    return not ko and len(typs) == 53 and min(vus["Conforme"], vus["Non conforme"]) >= 15, (vus, len(typs), ko[:3])


def b18_relation(n=150):
    """Plateaux tirés, de chaque matériau du menu : c refait par dichotomie, le plus grand qui vérifie c ≤ t·√(f/(3·p(c))), au plus le bord, et au plus
    l'épaisseur pour un bois massif ; l'aire comptée est celle de ce c ; « entier » si, et seulement si, c va jusqu'au bord."""
    rnd, ko, vus = random.Random(18), [], {"massif": 0, "autre": 0, "borne": 0}
    f_de = {"Bois C24": "16,6", "Azobé": "48", "OSB": "10", "S235": "235", "S355": "355", "Autre": "30"}
    for _ in range(n):
        mat = rnd.choice(OP.MATERIAUX)
        A, B, t, P, sem = rnd.choice([400, 600, 800, 1000]), rnd.choice([400, 600, 800]), rnd.choice([18, 40, 60, 80, 120]), rnd.randint(5, 90), rnd.choice([100, 150, 300])
        e = dalle_sous_plateau(mat, f_de.get(mat, "100"), str(A), str(B), str(t), str(P), str(sem))
        li = lignes_de(e, "plateau")[""]
        f = float(f_de.get(mat, "100").replace(",", "."))
        massif = mat in ("Bois C24", "Azobé")
        bord = min((A - sem) / 2, (B - sem) / 2)
        lim = min(bord, t) if massif else bord
        lo, hi = 0.0, lim                                    # c − t·√(f/(3·p)) croît avec c si t²f/(3P') < … : le point fixe est unique, ou lim
        tient = lambda c: c <= t * math.sqrt(f * (sem + 2 * c) ** 2 / (3 * 1.5 * P * 1e3)) + 1e-9  # noqa: E731
        if tient(lim):
            lo = lim
        else:
            for _ in range(80):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if tient(mid) else (lo, mid)
        vus["massif" if massif else "autre"] += 1
        vus["borne"] += massif and lo == t < bord
        if not (pres(li["E"], lo, 1e-3) and pres(li["a_eff"], sem + 2 * lo, 1e-3) and li["complet"] == (lo >= bord - 1e-6)):
            ko.append((mat, A, B, t, P, sem, li["E"], lo, li["complet"], bord))
    return not ko and vus["massif"] >= 25 and vus["autre"] >= 25 and vus["borne"] >= 10, (vus, ko[:4])


essai("18 · azobé 800 × 800 × 80, semelle 300, 30 kN : avant 800 × 800 mm comptés, « Conforme · 88 % » → après 460 × 460, 118 % ; l'acier ne bouge pas", b18_etat)
essai("18 · le madrier livré ne bouge pas sous 150 × 150 ; un plateau C24 de 600 × 600 × 75 : avant « Non conforme, répartiteur exigé » → après « Conforme », comme de 300 × 300",
      b18_madrier)
essai("18 · 40 plateaux agrandis, bois et acier : le jugement ne s'aggrave jamais ; l'azobé 800 × 800 × 80, sur 53 hourdis, jugé comme scié à 460", b18_plus_grand)
essai("18 · 150 plateaux tirés, tous les matériaux : c refait par dichotomie, au plus l'épaisseur pour un bois massif et pour lui seul", b18_relation)

# ------------------------------------------------------------------ BOIS-10 · le conseil d'un cas non conforme nomme une action possible
print("\n=== 10 · file d'étais sur un hourdis du catalogue : le conseil nomme une action possible à l'écran ===")
CONSEIL_FILE = "File d'étais : décrire chaque étai comme un étançon (section 3 « Charges »), ou saisir p adm de la membrure (section 2 « Hourdis »)."
CONSEIL_APPUI = "Section 3 « Charges » : un plateau ou une filière sous chaque appui (répartiteur exigé)"
CONSEIL_FILIERE = "Section 4 « Répartiteurs » : proposer une filière sous les appuis en défaut"


def file_detais(p, *plus, L="7,2", typ="SPZ 500-14-2Y"):
    return note(*hourdis(L, typ), (["charges", "+"], "lineaire"), (["charges", 0, "p"], p), *plus)


def b10_file():
    """SPZ 500-14-2Y, L 7,2, une file de 2,4 m à 0,5 kN/m (1,2 kN) : le calcul ne change pas (« Non conforme · 11 % », dix lignes « répartiteur exigé »).
    Le conseil envoyait poser un plateau « sous chaque appui » : une file n'en accepte pas. Les deux actions qu'il nomme enlèvent le rouge."""
    e = file_detais("0,5")
    r, t = calc(e), lu(W.resultat(e)["resultat"])
    padm = file_detais("0,5", (["plancher", "hourdis", "p_loc_adm"], "0,5"))
    etais = note(*hourdis("7,2", "SPZ 500-14-2Y"), *[x for k, y in enumerate(("4", "4,8", "5,6")) for x in etancon("0,4", "3,6", y, k=k)], *[tole("600 × 600 × 20", k) for k in range(3)])
    pose_ = W.modifier(copy.deepcopy(e), ["appuis", 0, "repartiteur"], "plateau:Tôle acier S235 · 600 × 600 × 20")
    return (r["statut"] == "nok" and round(100 * r["taux_max"]) == 11 and sum(v["statut"] == "nok" for v in r["verifications"]) == 10 and pose_ is not None
            and CONSEIL_FILE in t and "sous chaque appui" not in t and "proposer une filière" not in t
            and [W.resultat(x)["resume"]["statut"] for x in (padm, etais)] == ["Conforme"] * 2 and W.resultat(padm)["resume"]["taux"] == 11,
            (r["statut"], r["taux_max"], t[-500:], [W.resultat(x)["resume"] for x in (padm, etais)]))


def b10_autres():
    """Un étançon nu garde le conseil d'avant ; avec une file, les deux ; une file ou un stock seuls dont la flexion dépasse 100 % : pas de « filière
    sous les appuis en défaut » quand il n'y a pas d'appui (« Aucun appui en défaut : rien à proposer »)."""
    nu = note(*hourdis("7,2", "SPZ 500-14-2Y"), *etancon("5", "3,6", "4,2"))
    deux = note(*hourdis("7,2", "SPZ 500-14-2Y"), *etancon("5", "3,6", "4,2"), (["charges", "+"], "lineaire"), (["charges", 1, "p"], "0,5"))
    d = [(["plancher", "type"], "dalle")]
    file_ = note(*d, (["charges", "+"], "lineaire"), (["charges", 0, "p"], "60"))
    stock = note(*d, (["charges", "+"], "surfacique"), (["charges", 0, "q"], "90"))
    vide = note(*hourdis("9", "SP 200-4X"), (["plancher", "q_presentes"], "30"))
    ta, tb, tf, ts, tv = (lu(W._messages(cas(x), W._calculer(x, cas(x)))) for x in (nu, deux, file_, stock, vide))
    boutons = ["Proposer une filière" in lu(W.resultat(x)["donnees"]) for x in (nu, deux, file_, stock, vide)]
    return (ta == CONSEIL_APPUI + "." and tb == f"{CONSEIL_APPUI} ; {CONSEIL_FILE}"
            and tf.endswith("File d'étais : décrire chaque étai comme un étançon (section 3 « Charges »), puis proposer une filière dessous.") and CONSEIL_FILIERE not in tf + ts + tv
            and boutons == [True, True, False, False, False]
            and ts.endswith("Section 3 « Charges » : un stock plus léger, ou à une autre place.") and all(calc(x)["statut"] == "nok" for x in (nu, deux, file_, stock, vide)),
            (ta, tb, tf, ts, tv, boutons))


def b10_proposer():
    """Le conseil « proposer une filière » mène à une proposition, jamais à « rien à proposer » (relecture du 24/12/2026 : 16 fois sur 94). La membrure
    seule en défaut (SP 320-11, p_adm 1,2 N/mm², 60 kN : 222 %) : la filière la soulage. Un appui déjà sur une filière (HEB 140 × 2,40 m sous 80 kN,
    138 %) : une autre filière, pas de bouton. T2 seulement « exigé » : le bouton le soulage aussi."""
    membrure = note(*hourdis("7,2", "SP 320-11"), (["plancher", "hourdis", "p_loc_adm"], "1,2"), *etancon("60", "3,6", "4,2"))
    dessus = note(*hourdis("7,2", "SP 265-6X"), *etancon("80", "3,6", "4,2"), *pose("2,4", "3,6", "4,2", "HEB 140"))
    nu = note(*hourdis("7,2", "SP 320-11"), *etancon("5", "3,6", "4,2"))
    textes = [lu(W.resultat(x)["resultat"]) for x in (membrure, dessus, nu)]
    boutons = ["Proposer une filière" in lu(W.resultat(x)["donnees"]) for x in (membrure, dessus, nu)]
    f, g = propose(membrure)[1], propose(nu)[1]
    return ("222 %" in textes[0] and CONSEIL_FILIERE in textes[0] and f is not None and calc(f)["statut"] in ("ok", "attention") and g is not None and manque(g) == []
            and "138 %" in textes[1] and CONSEIL_FILIERE not in textes[1] and "Section 4 « Répartiteurs » : une filière plus longue ou plus raide, ou à une autre place" in textes[1]
            and boutons == [True, False, True], (textes[0][-260:], textes[1][-260:], boutons))


def b10_relation(n=80):
    """Cas tirés (hourdis du catalogue et dalle ; étançons, files, stocks, engins) : le conseil ne parle d'un plateau que si un appui l'exige, d'une filière
    proposée que si le bouton a un appui à soulager, d'une file que s'il y en a une ; et une file dont la membrure est exigée le dit toujours."""
    rnd, ko, vus = random.Random(10), [], {"nok": 0, "file": 0, "appui": 0}
    fr = lambda x: str(round(x, 2)).replace(".", ",")  # noqa: E731
    for _ in range(n):
        s = [*hourdis("7,2", rnd.choice(["SPZ 500-14-2Y", "SP 200-6X", "SP 320-11"]))] if rnd.random() < 0.7 else [(["plancher", "type"], "dalle")]
        for k in range(rnd.randint(1, 3)):
            typ = rnd.choice(["ponctuel", "lineaire", "surfacique", "engin"])
            if typ == "engin":
                s += [(["charges", "+engin"], NACELLE), *[(["charges", k, "P", j], fr(rnd.uniform(2, 20))) for j in range(4)], (["charges", k, "x"], "3,6")]
            else:
                s += [(["charges", "+"], typ), (["charges", k, {"ponctuel": "P", "lineaire": "p", "surfacique": "q"}[typ]], fr(rnd.uniform(0.5, 40)))]
        e = note(*s)
        r = calc(e)
        if r["statut"] != "nok":
            continue
        c = W._calculer(e, cas(e))
        groupes = OP.groupes_en_defaut(cas(e), r, c["plancher"], c["index"])
        t = lu(W._conseil(cas(e), r, groupes))
        appuis = [c for c in cas(e)["charges"] if c["type"] in ("engin", "ponctuel")]
        exiges = [v["objet"].split(" sous ")[-1] for v in r["verifications"] if v["statut"] == "nok" and v["taux"] is None]
        sur_file, sur_appui = [x for x in exiges if x.startswith("F")], [x for x in exiges if not x.startswith("F")]
        vus["nok"] += 1
        vus["file"] += bool(sur_file)
        vus["appui"] += bool(sur_appui)
        if (CONSEIL_APPUI in t) != bool(sur_appui) or (CONSEIL_FILE.rstrip(".") in t) != bool(sur_file) or (CONSEIL_FILIERE in t and not (appuis and groupes)) or not t \
                or bool(groupes) != ("Proposer une filière" in lu(W.resultat(e)["donnees"])):
            ko.append((t, [c["type"] for c in cas(e)["charges"]], exiges[:3]))
    return not ko and vus["nok"] >= 40 and vus["file"] >= 12 and vus["appui"] >= 12, (vus, ko[:3])


essai("10 · file d'étais de 0,5 kN/m, SPZ 500 : avant « un plateau ou une filière sous chaque appui », impossible → après « décrire chaque étai comme un "
      "étançon, ou saisir p_adm de la membrure » ; chacune des deux rend « Conforme »", b10_file)
essai("10 · un étançon, une file, un stock, aucune charge : chaque conseil a son action à l'écran, et le calcul ne change pas", b10_autres)
essai("10 · 80 cas tirés : le conseil ne nomme jamais une action que l'écran ne permet pas", b10_relation)
essai("10 · la membrure seule en défaut, un appui déjà sur une filière : avant « proposer une filière » → « rien à proposer » ; après une proposition, ou un autre conseil",
      b10_proposer)

# ------------------------------------------------------------------ la note d'un cas qui a beaucoup d'appuis
print("\n=== La note · un cas de beaucoup d'appuis tient dans ses deux pages ===")


def nacelle_et_etancons(n, rep):
    """Dalle h 0,25, L 6 ; une nacelle (4 × 8 kN) et ``n`` étançons de 15 kN, tous sur le même répartiteur."""
    s = [*fiche("plateau", "Bois C24", "16,6", "400", "400", nom="Plateau C24"), *DALLE20, (["plancher", "L"], "6"), (["plancher", "dalle", "h"], "0,25"),
         (["plancher", "dalle", "d"], "0,22"), (["plancher", "dalle", "As_inf"], "3140"), (["params", "k_flexion_heft240"], "2,5"), (["charges", "+engin"], NACELLE),
         *[(["charges", 0, "P", j], "8") for j in range(4)], (["charges", 0, "x"], "2"), (["charges", 0, "y"], "2,5")]
    for k in range(n):
        s += etancon("15", f"{0.6 + 0.6 * k:.1f}".replace(".", ","), "6,5", k=k + 1)
    return note(*s, *[(["appuis", k, "repartiteur"], f"plateau:{rep}") for k in range(4 + n)])


def note_remplie():
    """Sept appuis sur des plateaux en bois : le tableau de la page 1 passait de 48 pt sous l'encadré « Conclusion », et le site refusait la note. Les
    lignes d'un même plateau se réunissent (« ×7 », la pire, nommée par son appui), puis celles d'un même effet local. De 3 à 8 étançons, sur bois et
    sur tôles : aucun débordement, la note se télécharge, et le pire de chaque nature y est. Avec un étançon, rien ne change : une ligne par appui."""
    ko, variantes = [], set()
    for rep in ("Plateau C24", "Tôle acier S235 · 600 × 600 × 20"):
        for n in (3, 5, 8):
            e = nacelle_et_etancons(n, rep)
            p1, vs = pages(e)[0], calc(e)["verifications"]
            variantes.add(NT.derniere_variante)
            manques = [q for q in ("pression localisée", "poinçonnement", "poinçonnement au nu")
                       for t in [round(100 * max(v["taux"] for v in vs if v["objet"].startswith(q + " sous ")))] if not re.search(rf"{q} sous [^%]* {t} %", p1)]
            manques += [] if rep[0] == "T" else [t for t in [round(100 * max(v["taux"] for v in vs if v.get("critere") == "écrasement"))] if not re.search(rf"écrasement[^%]* {t} %", p1)]
            f = W.telecharger(e, "note_pdf")
            if NT.derniers_avertissements or manques or f["type"] != "application/pdf" or (NT.derniere_variante == "plateaux réunis" and f"plateau ×{4 + n}" not in p1):
                ko.append((rep, n, NT.derniere_variante, NT.derniers_avertissements, manques))
    seul = pages(nacelle_et_etancons(1, "Tôle acier S235 · 600 × 600 × 20"))[0]
    return (not ko and {"plateaux réunis", "appuis réunis"} <= variantes and len(re.findall(r"poinçonnement sous (?:E1\.R\d|T1) \d", seul)) == 5 and not re.search("(?:local|plateau) ×", seul),
            (ko, variantes, NT.derniere_variante))


essai("la note de 7 à 12 appuis sur plateaux : avant 48 pt de tableau sous la conclusion, et la note refusée → après deux pages, le pire de chaque nature ; "
      "avec 5 appuis, une ligne par appui comme avant", note_remplie)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
