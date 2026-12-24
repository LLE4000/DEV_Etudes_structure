# -*- coding: utf-8 -*-
"""Charges sur plancher — les états, les positions admissibles, les répartiteurs et les saisies : corrections du recalcul du
24/12/2026 (docs/plancher/CHARGES_PLANCHER.md § 13).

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

from plancher.charges import etat as ET  # noqa: E402
from plancher.charges import note as NT  # noqa: E402
from plancher.charges import operations as OP  # noqa: E402
from plancher.charges import verification as V  # noqa: E402
import api_web.plancher as W  # noqa: E402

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


def lu(h) -> str:
    """Ce que l'œil lit d'un fragment HTML : sans balises, les espaces réduits (insécables et fines comprises)."""
    t = re.sub(r"<style.*?</style>", " ", h, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)).replace("\u00a0", " ").replace("\u202f", " ")).strip()


def note(*saisies):
    """Une note neuve et les saisies de l'écran ; une saisie refusée fait lever (l'état d'essai est faux)."""
    return W._faire(W.nouvel_etat(), *saisies)


def cas(e):
    return ET.cas_actif(e)


def calc(e):
    return W._calculer(e, cas(e)).get("res") or {}


def etancon(P, x, y, sem="150", k=0):
    return [(["charges", "+"], "ponctuel"), (["charges", k, "P"], P), (["charges", k, "x"], x), (["charges", k, "y"], y),
            (["charges", k, "a"], sem), (["charges", k, "b"], sem)]


def hourdis(L, typ):
    return [(["plancher", "L"], L), (["plancher", "hourdis", "type_cat"], typ + E18)]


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
            and "À vérifier" in lu(s["statut_html"]) and "À vérifier · 80 %" in t and "Conforme" not in t and "Conforme" not in lu(s["statut_html"])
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
    """Le résumé de la NOTE prend le cas le plus défavorable : non conforme, puis à vérifier, puis le plus chargé."""
    ok, av, nok = ({"statut": s, "taux_max": t, "a_verifier": a, "gouverne": {"famille": "flexion", "objet": "H1", "taux": t}}
                   for s, t, a in (("attention", 0.97, []), ("attention", 0.50, [1]), ("nok", 0.29, [])))
    e = {"cas": [{"nom": n} for n in ("A", "B", "C")]}
    vus = [W.resume_note(e, rs)["statut"] for rs in ([ok, av], [ok, av, nok], [ok, ok])]
    return vus == ["À vérifier", "Non conforme", "Conforme, attention"], vus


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
    """Les intervalles que la phrase ANNONCE : « de a à b m », « à a m »."""
    x = lambda s: float(s.replace(",", "."))  # noqa: E731
    return [(x(a), x(b)) for a, b in re.findall(r"de (\d+,\d+) à (\d+,\d+) m", phrase)] + [
        (x(a), x(a)) for a in re.findall(r"(?:: |, |et )à (\d+,\d+) m", phrase)]


def bandeau(e):
    """Les couleurs du bandeau de l'écran, de gauche à droite."""
    s = next(v for v in W.resultat(e)["vues"] if v["cle"] == "balayage")["svg"].split("<p class")[0]
    return re.findall(r'<rect [^>]*fill="(#86efac|#fca5a5|#fcd34d)"', s), lu(s)


def taux_flexion(L, w, M_Rd, a, P):
    """max sur x de w·x·(L − x)/2 + le triangle de P en a, sur 1 mm, divisé par M_Rd."""
    xs = [k * 1e-3 for k in range(int(L * 1e3) + 1)]
    return max(w * x * (L - x) / 2 + (P * x * (L - a) / L if x <= a else P * a * (L - x) / L) for x in xs) / M_Rd


def b05():
    """Nacelle ciseaux 4 × 8 kN sans répartiteur, SP 320-11, L 7,2 : aucune p_adm au catalogue, chaque roue est « répartiteur
    exigé » (P-5) — 56 positions sur 56 non conformes, à 39 % au plus."""
    e = engin(NACELLE, "8", "7,2", "SP 320-11")
    b, s = balaye(e), W.resultat(e)
    coul, _ = bandeau(e)
    t, p2 = lu(next(v for v in s["vues"] if v["cle"] == "balayage")["svg"]), pages(e)[1]
    return (len(b["points"]) == 56 and b["x_admissibles"] == [] and max(p["taux"] for p in b["points"]) < 0.40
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


def phrases():
    """Une, deux, trois zones ; une position seule ; rien, avec et sans répartiteur exigé."""
    f = lambda z, n=9, exige=False: OP.legende_balayage({"zones": z, "x_admissibles": [0.0] * n, "points": [None] * 73, "repartiteur_exige": exige})  # noqa: E731
    vus = [f([[0.85, 6.35]]), f([[0.0, 1.0], [2.0, 2.0], [3.0, 4.5]]), f([[3.6, 3.6]], 1), f([], 0), f([], 0, True)]
    tete = "Positions admissibles du centre de l'engin : "
    return vus == [tete + "de 0,85 à 6,35 m par pas de 10 cm (9 positions sur 73).",
                   tete + "de 0,00 à 1,00 m, à 2,00 m et de 3,00 à 4,50 m par pas de 10 cm (9 positions sur 73).",
                   tete + "à 3,60 m par pas de 10 cm (1 position sur 73).",
                   "Aucune position admissible le long de la portée avec les charges et répartiteurs actuels.",
                   "Aucune position admissible : répartiteur exigé."], vus


def derniere_position():
    """MRT 2150 (pieds à ± 2,35 m), L 6,7 : la dernière position est 6,70 − 2,35 = 4,35 m, le pied SUR l'appui B. Le cumul des pas de
    0,10 m l'y posait à 6,700000000000001 m : refusée, « hors du plancher »."""
    e = engin("Télescopique rotatif (type MRT 2150) · levage sur stabilisateurs", "34", "6,7", "SP 400-11", tole("600 × 600 × 20"), (["appuis", 0, "idem"], "1"))
    b = balaye(e)
    return b["points"][-1]["x"] == 4.35 and b["points"][-1]["statut"] == "ok" and b["zones"] == [[2.35, 4.35]], (b["points"][-1], b["zones"])


def b04_filiere_partagee():
    """L'engin partage sa filière (HEB 140 en x 3,6) avec un étançon : la filière reste en place, l'engin ne peut être que dessus —
    les autres positions sont refusées, donc rouges, et la courbe du taux ne les traverse pas."""
    e = engin(PIED, "10", "7,2", "SP 265-8X", *[(c[0] if c[0][1] == "+" else ["charges", 1] + c[0][2:], c[1]) for c in etancon("10", "3,6", "5,4", k=1)],
              (["appuis", 0, "repartiteur"], "filiere:nouvelle"), (["filieres", 0, "porte", 1], True))
    b = balaye(e)
    coul, _ = bandeau(e)
    svg = next(v for v in W.resultat(e)["vues"] if v["cle"] == "balayage")["svg"].split("<p class")[0]
    points = [m.split() for m in re.findall(r'<polyline points="([^"]+)"', svg)]
    return (b["zones"] == [[3.5, 3.7]] and {p["statut"] for p in b["points"]} == {"ok", "refus"}
            and coul.count(VERT) == 3 and coul.count(ROUGE) == 70 and [len(x) for x in points] == [3], (b["zones"], coul.count(VERT), points[:2]))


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
essai("04 · la phrase : une zone (les octets d'avant), trois zones, une position seule, aucune — et pourquoi", phrases)
essai("04 · la dernière position d'un balayage, un pied sur l'appui B : avant refusée (arrondi de la machine, 20 positions sur 21) → après "
      "calculée", derniere_position)
essai("04 · une filière partagée avec une autre charge : les positions refusées sont rouges et la courbe du taux s'y coupe", b04_filiere_partagee)
essai("05 et 04 · 60 engins tirés : une position annoncée admissible est conforme au calcul direct, et réciproquement ; le bandeau de même",
      b04_relation)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
