# -*- coding: utf-8 -*-
"""Rigidité du sol : ce qui met un k en doute se lit PARTOUT (second audit du 23/12/2026, api_web/sol.py) — le niveau de la note, le
titre de l'enveloppe, la colonne des résultats, le zonage et la page que reprend le Générateur SAF lisent UNE liste (``_graves``).

LE RECALCUL QUI FAIT FOI (``k_main``, refait ici sans rien lire du module) — le profil de départ : 2 m de limon (M = 22 MPa,
γ = 18), 4 m de sable (37 MPa, 19), 14 m d'argile (37 MPa, 19), semelle 2 × 2 m, sans nappe :

    q_net = q − Σ γ·h au-dessus de l'assise ; Δσ(z) = q_net·4·I(1 ; 1 ; z) (Newmark, forme de Holl) ; w = Σ Δσ·dz / M(D + z),
    jusqu'à la première tranche au-delà de B où Δσ ≤ 0,20·σ'v0 ; k = q_net / w.

  - D = 5 m, q = 250 kPa : CPT01 k = 22,64 MN/m³ ; CPT02 (2 + 2 = 4 m de sol) n'a RIEN sous l'assise : k n'existe pas.
  - q = 40 kPa, assise en cote à −2,00 : CPT01 (terrain 0,00) porte 18 × 2 = 36 kPa de terres, q_net = 4 kPa, k = 26,49 ; CPT02
    (terrain 0,50) en porte 18 × 2 + 19 × 0,5 = 45,5 kPa > 40 : la pression nette est nulle, k n'existe pas.
  - assise à −1,00, terrain de CPT02 à −2,00 : 15,71 et 13,43 MN/m³ ; CPT02 est calculé comme une semelle posée en surface.

Avant : « Enveloppe tous sondages », note « Consultation », zonage « 0,00–22,64 », aucune réserve ; le Générateur SAF reprenait
ces k et disait « Conforme ».

    /usr/bin/python3.12 tests/test_sol_reserves.py
"""
import contextlib
import copy
import json
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RACINE, os.path.join(RACINE, "tests")]

from api_web import commun as C  # noqa: E402
from api_web import note_saf as NS  # noqa: E402
from api_web import routeur as RT  # noqa: E402
import compositions_dessin as CD  # noqa: E402
from api_web import sol as M  # noqa: E402
from sol import theorie as ST  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:700]}"))


@contextlib.contextmanager
def mute(module, nom, valeur):
    avant = getattr(module, nom)
    setattr(module, nom, valeur)
    try:
        yield
    finally:
        setattr(module, nom, avant)


def texte(h):
    t = re.sub(r"<[^>]+>", " ", h or "")
    return re.sub(r"\s+", " ", t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&#x27;", "'").replace("&quot;", '"')
                  .replace(C.NBSP, " ")).strip()


def req(module="sol", **k):
    r = json.loads(RT.traiter(json.dumps(dict(module=module, **k))))
    assert r["ok"], r.get("erreur")
    return r


def note(mods, module="sol"):
    """Une note conduite par l'écran : la réponse après la dernière saisie."""
    r = req(module, action="nouveau")
    for ch, v in mods:
        r = req(module, action="modifier", etat=r["etat"], chemin=[str(c) for c in ch], valeur=v)
        assert r["message"] is None, (ch, v, r["message"])
    return r


# ================================================================== le recalcul à la main
def holl(b, l, z):
    m, n = b / z, l / z
    r = math.sqrt(m * m + n * n + 1.0)
    return (m * n / r * (1.0 / (1.0 + m * m) + 1.0 / (1.0 + n * n)) + math.atan(m * n / r)) / (2.0 * math.pi)


def k_main(couches, B, L, q, D, nappe=None, pos="centre", crit=0.2, dz=0.05, net=True):
    """k (MN/m³) d'un profil [(h, M, γ)] depuis le terrain ; un MOT quand il n'existe pas."""
    B, L = min(B, L), max(B, L)
    couches = [c for c in couches if c[0] > 0]
    H = sum(c[0] for c in couches)

    def a(z):
        c = 0.0
        for h, m, g in couches:
            if z <= c + h:
                return m
            c += h
        return couches[-1][1]

    def sv(z):
        s, c = 0.0, 0.0
        for h, m, g in couches:
            s += g * min(h, max(0.0, z - c))
            c += h
        return s + max(0.0, z - c) * couches[-1][2]
    if all(c[1] <= 0 for c in couches):
        return "aucun module"
    qn = q - sv(D) if net else q
    if qn <= 0:
        return "pression nette nulle"
    if H - D <= 1e-12:
        return "rien sous l'assise"
    infl = {"centre": lambda z: 4 * holl(B / 2, L / 2, z), "bord_long": lambda z: 2 * holl(B, L / 2, z), "bord_court": lambda z: 2 * holl(B / 2, L, z),
            "angle": lambda z: holl(B, L, z)}[pos]
    w, z, fin = 0.0, 0.0, min(H - D, 6 * B)
    while z < fin - 1e-9:
        p = min(dz, fin - z)
        zm = z + p / 2
        z += p
        if a(D + zm) <= 0:
            return "couche sans module"
        ds = qn * infl(zm)
        w += ds * p / (a(D + zm) * 1000.0)
        u = max(0.0, D + zm - nappe) * 9.81 if nappe is not None else 0.0
        if z >= min(B, fin) and ds <= crit * max(sv(D + zm) - u, 1.0):
            break
    return qn / w / 1000.0


def profil(s):
    return [(float(c["h"]), float(c["M"]), float(c["gamma"])) for c in s["couches"]]


PLUS = (["sondages", "+"], 1)
CROIT = M._essai_fs_demo("croit")
QTM = "Profondeur;qc\n" + "\n".join(f"{0.2 * i:.1f};{(2.0 + 0.1 * 0.2 * i) / 0.00980665:.1f}".replace(".", ",") for i in range(1, 61))     # des t/m², sans le dire
# (cause, saisies, niveau, libellé de l'enveloppe, réserve attendue, ce que l'écran en dit, [k à la main par sondage])
CAUSES = [
    ("rien sous l'assise d'un sondage", (PLUS, (["q"], "250"), (["D"], "5"), (["sondages", 1, "couches", 2, "-"], 1), (["sondages", 1, "couches", 1, "h"], "2")),
     "Enveloppe des 1 sondages calculés sur 2", "k non calculable pour CPT02 : aucune couche sous le niveau d'assise.",
     "CPT02 : k non calculable, aucune couche sous le niveau d'assise. Les valeurs ci-dessous ne couvrent que 1 sondage(s) sur 2."),
    ("pression nette nulle d'un sondage", (PLUS, (["q"], "40"), (["D"], "2"), (["cotes", "mode"], "cote"), (["cotes", "terrains", "2"], "0,5")),
     "Enveloppe des 1 sondages calculés sur 2", "k non calculable pour CPT02 : pression nette nulle (q ≤ poids des terres excavées).",
     "CPT02 : k non calculable, pression nette nulle (q ≤ poids des terres excavées). Les valeurs ci-dessous ne couvrent que 1 sondage(s) sur 2."),
    ("terrain sous l'assise", (PLUS, (["cotes", "mode"], "cote"), (["cotes", "terrains", "2"], "-2")),
     "Enveloppe tous sondages", "CPT02 : terrain sous l'assise.", "CPT02 : son terrain (cote −2,00) est SOUS l'assise (cote −1,00)."),
    ("couche sans module sous l'assise", (PLUS, (["sondages", 1, "couches", 1, "M"], "0")),
     "Enveloppe des 1 sondages calculés sur 2", "k non calculable pour CPT02 (une couche sans module M sous l'assise).", "CPT02 : k non calculable. profil incomplet"),
    ("sondage écarté", (PLUS, *(((["sondages", 1, "couches", j, "M"], "0")) for j in range(3))),
     "Enveloppe des 1 sondages calculés sur 2", "CPT02 n'entre pas dans les résultats : aucune couche ne porte de module M.",
     "CPT02 n'entre pas dans les résultats : aucune couche ne porte de module M. Les valeurs ci-dessous ne couvrent que 1 sondage(s) sur 2."),
    ("profil trop court", ((["sondages", 0, "couches", 2, "-"], 1), (["sondages", 0, "couches", 1, "h"], "1")),
     "Enveloppe tous sondages", "Profil trop court pour CPT01 : k est surestimé.", "Profil trop court — k surestimé. Pour CPT01"),
    ("couches qui ne résument plus l'essai", ((["B"], "8"), (["L"], "8"), (["q_net"], "false"), (["sondages", 0, "colle"], CROIT), (["sondages", 0, "import", "valider"], 1), (["B"], "1"), (["L"], "1")),
     "Enveloppe tous sondages", "Les couches de CPT01 ne résument plus l'essai pour cette fondation : k y sort 23 % trop grand.",
     "CPT01 : ces couches ne résument plus l'essai pour cette fondation, k y sort 23 % trop grand. « Redécouper l'essai » les refait."),
    ("mesures hors de ce qu'un cône mesure", ((["sondages", 0, "colle"], QTM), (["sondages", 0, "import", "valider"], 1)),
     "Enveloppe tous sondages", "CPT01 : la moitié des qc dépasse 60 MPa : vérifier l'unité de qc.", "CPT01 : la moitié des qc dépasse 60 MPa : vérifier l'unité de qc."),
]
A_LA_MAIN = {"rien sous l'assise d'un sondage": (22.64, None), "pression nette nulle d'un sondage": (26.49, None), "terrain sous l'assise": (15.71, 13.43)}


def zones(rep, page):
    """Le zonage partout où il s'écrit : le bloc de l'écran, sa fenêtre, la vue « Tableau », la page reprise."""
    vue = next(v["svg"] for v in rep["vues"] if v["cle"] == "scia")
    return {"écran": texte(rep["resultat"].split('data-theme="1"')[1].split("</section>")[0]), "fenêtre": texte(rep["volets"].split('id="ck-s1"')[1]),
            "vue": texte(vue), "page": " | ".join(" ".join(li) for b in page["blocs"] if b["titre"] == "Zonage de la dalle" for li in b["lignes"])}


print("=== 1. Chaque cause : le niveau, le titre, le message, la réserve, le zonage")
REP = {}
for cause, mods, libelle, reserve, dit in CAUSES:
    r = note(mods)
    f = r["etat"]["fondations"][0]
    p = M.page_resultats(r["etat"])
    t = texte(r["resultat"])
    REP[cause] = (r, p)
    z = zones(r, p)
    chk(f"{cause} : note « À compléter », « {libelle} », le message grave sous le verdict, la réserve « {reserve} », et aucun 0,00 dans le zonage",
        r["resume"]["niveau"] == p["niveau"] == "c" and p["statut"] == "À compléter" and f"{libelle} ·" in t and dit in t
        and r["resultat"].index('class="msg grave"') < r["resultat"].index('class="et-blocs"')
        and p["reserves"] == [reserve] and p["k"] and not any(re.search(r"(?<![\d,])0,00(?!\d)", x) for x in z.values()),
        (r["resume"], p["statut"], p["reserves"], t[:500], {k: v[:200] for k, v in z.items() if re.search(r"(?<![\d,])0,00(?!\d)", v)}))
fautes = []
for cause, ks in A_LA_MAIN.items():
    r, p = REP[cause]
    f = r["etat"]["fondations"][0]
    for i, (s, k) in enumerate(zip(f["sondages"], ks)):
        moi = k_main(profil(s), f["B"], f["L"], f["q"], M.SM._assise(f, s))
        lu = p["blocs"][0]["lignes"][i][2]
        if (k is None) != isinstance(moi, str) or (k is None and lu != "—") or (k is not None and (abs(moi - k) > 0.01 or lu != f"{C.fr(k, 2)} MN/m³")):
            fautes.append((cause, s["nom"], k, moi, lu))
chk("les k des trois états de l'audit, refaits à la main : 22,64 et rien ; 26,49 et rien ; 15,71 et 13,43 MN/m³ — ceux de la page, « — » quand il n'y en a pas", not fautes, fautes)
r, p = REP["rien sous l'assise d'un sondage"]
z = zones(r, p)
att = [C.fr(k_main(profil(r["etat"]["fondations"][0]["sondages"][0]), 2, 2, 250, 5, pos=pz), 2) for pz in ST.POSITIONS]
chk(f"… son zonage : {' ; '.join(att)} MN/m³, le seul sondage calculé (avant : « 0,00–22,64 », « 0,00–40,79 », « 0,00–40,79 », « 0,00–77,72 »), à l'écran, dans la fenêtre "
    "(« CPT01 22,64 · CPT02 — »), dans la vue et dans la page", [li[2] for li in p["blocs"][1]["lignes"]] == [f"{x} MN/m³" for x in att]
    and all(f"{x} MN/m³" in z["écran"] for x in att) and "CPT01 22,64 · CPT02 —" in z["fenêtre"] and "CPT02 — — — — —" in z["vue"] and "1 sondage(s) calculé(s)" in z["fenêtre"],
    (att, p["blocs"][1]["lignes"], z["fenêtre"][:300], z["vue"][:300]))
r3 = note((*CAUSES[0][1], PLUS))
gouv3 = re.findall(r'<div class="el (?:vc|vr) gov" data-calcul="\w+"[^>]*><div class="l1"><b>(CPT\d+)</b>', r3["resultat"])
chk("la ligne qui gouverne est le plus petit k CALCULÉ (le zéro du sondage sans k l'emportait : aucune ligne n'était marquée)", gouv3 == ["CPT01", "CPT03"], gouv3)
r, p = note(((["q"], "15"),)), None
p = M.page_resultats(r["etat"])
chk("pression nette nulle partout (q = 15 kPa pour 18) : « Calcul impossible » comme avant, et le zonage dit « — », pas « 0,00 »",
    r["resume"]["statut"] == "Calcul impossible" and p["k"] == [] and not any("0,00" in x for k, x in zones(r, p).items() if k != "fenêtre")
    and [li[1:] for li in p["blocs"][1]["lignes"]] == [["k non calculable", "—"]] * 4 and "k centre = [min ; max] des deux bornes = —" in texte(r["volets"]), zones(r, p))
plaf = M.page_resultats({"version": 1, "actif": 0, "fondations": [dict(note(())["etat"]["fondations"][0], B=2.0, L=2.0, D=0.0, q=5000.0, critere=10)]})
sain = note((PLUS,))
chk("une note saine ne gagne ni message ni réserve : « Consultation », « Enveloppe tous sondages », page sans réserve ; un arrêt au plafond 6·B garde « Consultation » et sa réserve",
    sain["resume"]["niveau"] == "i" and "msg grave" not in sain["resultat"] and M.page_resultats(sain["etat"])["reserves"] == [] and "Enveloppe tous sondages" in texte(sain["resultat"])
    and plaf["niveau"] == "i" and plaf["reserves"] == ["Profil trop court pour CPT01 : k est surestimé."], (sain["resume"], plaf["niveau"], plaf["reserves"]))
incl = note((PLUS, (["q"], "62"), (["sondages", 1, "couches", 0, "h"], "3,2"), (["sondages", 1, "couches", 1, "M"], "0"), (["position"], "angle")))
pi = M.page_resultats(incl["etat"])
f = incl["etat"]["fondations"][0]
mk = [k_main(profil(f["sondages"][1]), 2, 2, 62, 1, pos=x) for x in ("centre", "angle")]
chk(f"une couche sans module que la diffusion n'atteint qu'au CENTRE, k lu à l'ANGLE (à la main : « {mk[0]} » au centre, {mk[1]:.2f} MN/m³ à l'angle) : k est donné à l'angle, compté dans "
    "l'enveloppe, et la réserve dit « au centre » (avant : « — » sur sa ligne, mais son k dans l'enveloppe)",
    mk[0] == "couche sans module" and pi["blocs"][0]["lignes"][1][2] == f"{C.fr(mk[1], 2)} MN/m³" and pi["niveau"] == "c"
    and pi["reserves"] == ["k non calculable au centre pour CPT02 (une couche sans module M sous l'assise)."] and "Enveloppe tous sondages" in texte(incl["resultat"])
    and pi["blocs"][1]["lignes"][0][2] == "15,71 MN/m³".replace("15,71", C.fr(k_main(profil(f["sondages"][0]), 2, 2, 62, 1), 2)), (mk, pi["blocs"], pi["reserves"]))

print("\n=== 2. Le Générateur SAF ne conclut jamais « Conforme » sur un tel sol")


def textes(x):
    """Tous les textes des planches de la note du Générateur SAF."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, (dict, list, tuple)):
        for v in (x.values() if isinstance(x, dict) else x):
            yield from textes(v)


R4 = tuple((["reactions", 0, "P", i], v) for i, v in enumerate(("350", "440", "440", "350")))
etats = {}
for cause, (r, p) in REP.items():
    s = note((*R4, (["limite"], "3"), (["sol", "reprise"], {"nom": "Sol", "etat": r["etat"]})), "saf")
    etats[cause] = (s["resume"]["statut"], p["reserves"][0] in texte(s["donnees"]), p["reserves"][0] in texte(s["resultat"]),
                    any("k repris de la note" in t and p["reserves"][0] in t for t in textes(NS.sections(s["etat"]))))
saine = note((*R4, (["limite"], "3"), (["sol", "reprise"], {"nom": "Sol", "etat": note(((["B"], "8"), (["L"], "8")))["etat"]})), "saf")["resume"]["statut"]
chk("les huit notes reprises : « À vérifier », la réserve écrite sous « Repris de », dans la carte SOL et dans la note (avant : « Conforme », sans un mot, pour cinq d'entre elles) ; une "
    f"note saine : « {saine} »", all(e == ("À vérifier", True, True, True) for e in etats.values()) and saine.startswith("Conforme"), etats)

print("\n=== 3. La relation générale, sur des états tirés au hasard")
rng = random.Random(24122026)
fautes, n, muets, sans_k, niveaux = [], 0, 0, 0, {"c": 0, "i": 0, "x": 0}
for _ in range(120):
    e = M.nouvel_etat()
    gestes = [(["q"], str(rng.choice((25, 60, 120, 250)))), (["D"], str(rng.choice((0.5, 1, 2, 3)))), (["B"], str(rng.choice((1, 2, 4)))), (["position"], rng.choice(list(ST.POSITIONS)))]
    ns = rng.randint(1, 3)
    gestes += [PLUS] * (ns - 1)
    for i in range(ns):
        d = rng.random()
        if d < 0.25:
            gestes += [(["sondages", i, "couches", 2, "-"], 1), (["sondages", i, "couches", 1, "h"], str(rng.choice((0.5, 1, 6))))]
        elif d < 0.45:
            gestes += [(["sondages", i, "couches", rng.randrange(3), "M"], "0")]
        elif d < 0.55:
            gestes += [(["sondages", i, "couches", j, "M"], "0") for j in range(3)]
    if rng.random() < 0.4:
        gestes += [(["cotes", "mode"], "cote")] + [(["cotes", "terrains", str(i + 1)], str(rng.choice((-3, -1, 0, 0.5, 1)))) for i in range(ns)]
    for ch, v in gestes:
        assert M.modifier(e, [str(c) for c in ch], v) is None, (ch, v)
    f = e["fondations"][0]
    c, p = M.calculer(f), M.page_resultats(e)
    n += 1
    niveaux[c["niveau"]] += 1
    moi = {}
    for i, s in enumerate(f["sondages"]):
        moi[i] = {pz: k_main(profil(s), f["B"], f["L"], f["q"], M.SM._assise(f, s), pos=pz) for pz in ST.POSITIONS}
    pos = f["position"]
    bons = [i for i in moi if not isinstance(moi[i][pos], str)]
    sans_k += len(moi) - len(bons)
    lib = (c["res"]["enveloppe"] or {}).get("libelle")
    for i, s in enumerate(f["sondages"]):
        if i not in bons and bons and not any(s["nom"] in x for x in p["reserves"]):
            fautes.append(("un sondage sans k que rien ne nomme", s["nom"], moi[i][pos], p["reserves"]))
    if bons:
        if lib != ("Enveloppe tous sondages" if len(bons) == len(moi) else f"Enveloppe des {len(bons)} sondages calculés sur {len(moi)}"):
            fautes.append(("libellé", lib, len(bons), len(moi)))
        if p["niveau"] == "c" and not p["reserves"]:
            muets += 1
        if len(bons) < len(moi) and p["niveau"] != "c":
            fautes.append(("niveau", p["niveau"], len(bons), len(moi)))
        env = c["res"]["enveloppe"]
        ks = [moi[i][pos] for i in bons]
        if abs(env["k_min"] / min(ks) - 1) > 0.01 or abs(env["k_max"] / max(ks) - 1) > 0.01:
            fautes.append(("enveloppe", env, ks))
    elif c["niveau"] not in ("c", "x"):
        fautes.append(("aucun k", c["niveau"]))
    for z in c["res"]["zonage"]:
        ks = [moi[i][z["position"]] for i in moi if not isinstance(moi[i][z["position"]], str)]
        if (not ks) != (z["k_haut"] == 0) or (ks and (abs(z["k_bas"] / min(ks) - 1) > 0.01 or abs(z["k_haut"] / max(ks) - 1) > 0.01)):
            fautes.append(("zonage", z, ks))
    if any("0,00" in li[2] for b in p["blocs"] for li in b["lignes"]):
        fautes.append(("0,00 dans la page", p["blocs"]))
chk(f"{n} notes tirées ({sans_k} sondages sans k ; niveaux {niveaux}) : l'enveloppe et chaque zone sont le min et le max de MES k, le titre compte les sondages calculés, chaque "
    "sondage sans k est nommé dans une réserve et met la note « À compléter », aucun 0,00", not fautes and sans_k > 40 and niveaux["i"] > 15, fautes[:4])
chk("… et jamais une note « À compléter » sans réserve (avant : une cause sur deux)", muets == 0, muets)

print("\n=== 4. Ce POUR quoi k est calculé, en nombres")


def semelle(mods):
    p_ = M.page_resultats(note(mods)["etat"])
    return tuple(p_[k] for k in ("B", "L", "D", "q", "position"))


lus = {"sondage 2 × 3 m": semelle(((["L"], "3"), (["q"], "60"))), "L < B : le petit côté d'abord": semelle(((["B"], "8"), (["L"], "6"), (["position"], "angle"))),
       "en cote, un sondage": semelle(((["cotes", "mode"], "cote"), (["cotes", "assise"], "-1,5"))),
       "en cote, deux profondeurs": semelle((PLUS, (["cotes", "mode"], "cote"), (["cotes", "terrains", "2"], "0,5"))),
       "théories 2 × 10 m": semelle(((["mode"], "theories"), (["theories", "L"], "10"))), "k = q / w": semelle(((["mode"], "rapide"),)),
       "abaque": semelle(((["mode"], "abaque"),)), "plat": semelle(((["mode"], "plat"),))}
att = {"sondage 2 × 3 m": (2.0, 3.0, 1.0, 60.0, "centre"), "L < B : le petit côté d'abord": (6.0, 8.0, 1.0, 150.0, "angle"), "en cote, un sondage": (2.0, 2.0, 1.5, 150.0, "centre"),
       "en cote, deux profondeurs": (2.0, 2.0, None, 150.0, "centre"), "théories 2 × 10 m": (2.0, 10.0, 0.0, 150.0, "centre"), "k = q / w": (None, None, None, 150.0, None),
       "abaque": (None,) * 5, "plat": (None,) * 5}
chk("la page reprise porte la semelle en NOMBRES (B le petit côté, L, D, q, la position) : un k ne vaut que pour elle ; rien quand la méthode n'en dit rien", lus == att,
    {k: (v, att[k]) for k, v in lus.items() if v != att[k]})

print("\n=== 5. Les théories comparées : deux formules pour une semelle CARRÉE")


def Is(r_):
    """Le coefficient de forme au centre d'un rectangle souple, r = L/B : la formule fermée, et l'intégrale de Boussinesq (1/r, en polaire)."""
    s = math.sqrt(1 + r_ * r_)
    n_ = 4000
    num = sum(min(0.5 / math.cos(t), r_ / 2 / math.sin(t)) for t in ((i + 0.5) / n_ * math.pi / 2 for i in range(n_))) * 4 * (math.pi / 2 / n_) / math.pi
    return 2 / math.pi * (r_ * math.log((1 + s) / r_) + math.log(r_ + s)), num


chk("à la main : Is = 1,122 ; 1,532 ; 2,105 pour L/B = 1 ; 2 ; 5 (formule fermée = intégrale) — 1,12 gardé pour toute longueur surestime k de 37 % à L/B = 2, de 88 % à L/B = 5",
    all(abs(Is(a)[0] - b) < 6e-4 and abs(Is(a)[0] - Is(a)[1]) < 1e-4 for a, b in ((1, 1.122), (2, 1.532), (5, 2.105)))
    and round(100 * (Is(2)[0] / 1.12 - 1)) == 37 and round(100 * (Is(5)[0] / 1.12 - 1)) == 88, [Is(a) for a in (1, 2, 5)])
rc, rl = note(((["mode"], "theories"),)), note(((["mode"], "theories"), (["theories", "L"], "10")))
# (26/12/2026, réunion de l'étape 5 — la suite SUIT : le dessin de l'écran porte ses COMPOSITIONS, ``dessin_kit.compositions`` ; le
#  mot s'y compte dans CHACUNE — deux fois, comme dans la liste — et non sur leur somme)
compte = {nom: [texte(x).count("semelle carrée") for x in (r_["resultat"], r_["volets"], *CD.compositions(r_["vues"][0]["svg"]).values())]
          for nom, r_ in (("2 × 2", rc), ("2 × 10", rl))}
chk("« semelle carrée » sur les deux lignes élastiques dès que L ≠ B — dans la liste, la fenêtre de calcul et chaque composition du dessin ; rien pour un carré ; "
    "les valeurs ne changent pas (15,61 et 12,26)",
    len(compte["2 × 10"]) >= 3 and set(compte["2 × 2"]) == {0} and set(compte["2 × 10"]) == {2} and all(f"{k} MN/m³" in texte(rl["resultat"]) for k in ("15,61", "12,26"))
    and texte(rl["resultat"]).count("massif homogène semi-infini · semelle carrée") == 2, compte)

print("\n=== 6. La relecture du 24/12/2026 : un k à une seule borne, un geste qui ne change pas k, l'arrondi d'une limite")
# à la main : le module M d'une couche mis à 0, son « module haut » resté : le tassement au module bas n'existe pas — k non plus. CPT01 seul : 15,44 MN/m³
QCS = "Profondeur (m);qc (MPa)\n" + "\n".join(f"{0.2 * i:.1f};{2 + 0.02 * i:.2f}".replace(".", ",") for i in range(1, 76))
SANS_BAS = [(["sondages", 1, "colle"], QCS), (["sondages", 1, "import", "valider"], 1), (["sondages", 1, "couches", 2, "M"], "0")]
deux_, un_ = note([PLUS] + SANS_BAS), note([([c[0], 0] + list(c[2:]), v) for c, v in SANS_BAS])
mk = k_main(profil(deux_["etat"]["fondations"][0]["sondages"][0]), 2, 2, 150, 1, nappe=3.0)      # (l'essai versé dans CPT02 coche la nappe de la fondation, à 3 m)
p2, p1 = M.page_resultats(deux_["etat"]), M.page_resultats(un_["etat"])
lignes = [li[1:] for b in p2["blocs"] for li in b["lignes"]]
chk(f"une couche de CPT02 sans module bas, son « module haut » resté : CPT02 n'a pas de k — « k non calculable », « — » —, l'enveloppe et le zonage sont ceux de CPT01 ({mk:.2f} MN/m³, refait "
    "à la main) (R-sol-07 : « Enveloppe tous sondages », k = 2,83 à 15,44, zones ouvertes par un zéro)", p2["k"] == [round(mk, 2)] * 2 and lignes[1] == ["k non calculable", "—"]
    and "Enveloppe des 1 sondages calculés sur 2" in texte(deux_["resultat"]) and not any(re.search(r"(?<![\d,])0,00(?!\d)", li[1]) for li in lignes) and p2["statut"] == "À compléter", (p2["k"], lignes))
chk("… seul, il n'a aucun k : pas de « valeur unique, à encoder dans SCIA » tirée de la seule borne haute", p1["k"] == [] and "valeur unique" not in texte(un_["resultat"]) and "2,83" not in texte(un_["resultat"]), p1["k"])
fautes, n = [], 0
for _ in range(40):                                       # la relation générale : une borne à zéro, deux bornes à zéro — partout où k se lit
    fr = lambda x: f"{x:.2f}".replace(".", ",")            # noqa: E731
    mods = [PLUS, (["q"], fr(rng.uniform(120, 300))), (["position"], rng.choice(("centre", "angle", "bord_long")))]
    for i_ in (0, 1):
        for j_ in range(3):
            mods += [(["sondages", i_, "couches", j_, "M"], "0" if rng.random() < 0.25 else fr(rng.uniform(3, 60))), (["sondages", i_, "couches", j_, "M_haut"], fr(rng.uniform(61, 90)))]
    f_ = note(mods)["etat"]["fondations"][0]
    res = M.calculer(f_)["res"]
    for r_ in res["resultats"]:
        n += 1
        fautes += [(z_, v) for z_, v in r_["zones"].items() if (v["k_bas_MNm3"] > 0) != (v["k_haut_MNm3"] > 0)]
    lus = [r_["zones"][f_["position"]] for r_ in res["resultats"] if r_["zones"][f_["position"]]["k_bas_MNm3"] > 0]
    att = (min(z_["k_bas_MNm3"] for z_ in lus), max(z_["k_haut_MNm3"] for z_ in lus)) if lus else None
    fautes += [] if (res["enveloppe"] is None) == (att is None) and (att is None or max(abs(a_ - b_) for a_, b_ in zip(att, (res["enveloppe"]["k_min"], res["enveloppe"]["k_max"]))) < 1e-9) else [att]
chk(f"{n} sondages aux modules tirés (un quart sans module bas, tous avec un module haut) : les deux bornes de k existent ou aucune, et l'enveloppe est celle des k complets", not fautes and n > 60, fautes[:3])

r = REP["couches qui ne résument plus l'essai"][0]
avant = M.page_resultats(r["etat"])
i_per = next(i_ for i_, s_ in enumerate(r["etat"]["fondations"][0]["sondages"]) if s_["points"])
apres = req(action="modifier", etat=r["etat"], chemin=["sondages", str(i_per), "redecouper"], valeur=1)
pa = M.page_resultats(apres["etat"])
chk("« Redécouper l'essai » cliqué, rien versé : k n'a pas bougé, la réserve « ne résument plus l'essai » et « À compléter » restent (R-sol-08 : elles tombaient, et le Générateur SAF disait "
    "« Conforme ») ; la rubrique du sondage, où l'aperçu est ouvert, ne le redit pas", pa["k"] == avant["k"] and pa["reserves"] == avant["reserves"] and any("résument plus" in x for x in pa["reserves"])
    and pa["statut"] == "À compléter" and "Le découpage a été fait pour une autre assise" in texte(r["donnees"]) and "Le découpage a été fait pour une autre assise" not in texte(apres["donnees"]), (pa["statut"], pa["reserves"]))
chk("… versé, l'essai résume de nouveau ses mesures : la réserve tombe", not any("résument plus" in x for x in M.page_resultats(
    req(action="modifier", etat=apres["etat"], chemin=["sondages", str(i_per), "import", "valider"], valeur=1)["etat"])["reserves"]))
f_ = copy.deepcopy(r["etat"]["fondations"][0])
s_ = f_["sondages"][i_per]
e1 = M.SE._ecart_tableau(f_, s_)
s_["points"] = [[z_, q_ * (1.6 if z_ > f_["D"] + 1.0 else 1.0), fs_] for z_, q_, fs_ in s_["points"]]
e2 = M.SE._ecart_tableau(f_, s_)
chk("deux essais aux MÊMES couches et aux mesures différentes : chacun son écart (l'écart gardé d'une requête à l'autre ne passe pas de l'un à l'autre)",
    e1 is not None and e2 is not None and abs(e1 - e2) > 0.02, (e1, e2))

fausses, n = [], 0
for pas in (0.05, 0.25):
    for _ in range(40):                                   # des couches franches, coupées au milieu de deux mesures : la limite tombe à 3,125 m, 2,075 m…
        zs, q_, qs = [round(pas * (i + 1), 2) for i in range(int(rng.uniform(8, 11) / pas))], rng.uniform(1, 12), []
        for z_ in zs:
            q_ = rng.choice((0.6, 1.2, 3.0, 8.0, 14.0)) if rng.random() < pas / 1.6 else q_
            qs.append(q_)
        e_ = M.nouvel_etat()
        for c_, v_ in ((["B"], rng.choice(("0,6", "0,8", "1"))), (["L"], rng.choice(("1", "1,2"))), (["D"], rng.choice(("0,8", "1,5"))), (["sondages", "0", "colle"], "Profondeur (m);qc (MPa)\n"
                       + "\n".join(f"{z_};{x_:.3f}" for z_, x_ in zip(zs, qs)).replace(".", ",")), (["sondages", "0", "import", "valider"], 1)):
            M.modifier(e_, c_, v_)
        n += 1
        x = M.SE._ecart_tableau(e_["fondations"][0], e_["fondations"][0]["sondages"][0])
        fausses += [(pas, x)] if x is not None and abs(x) > M.SS.ECART_ALERTE else []
chk(f"{n} essais au pas de 5 et de 25 cm sous une petite semelle, à peine versés : aucun n'est dit « ne résument plus l'essai » (R-sol-11 : la limite à 3,125 m, arrondie à 3,12, faisait passer une "
    "tranche d'une couche à l'autre ; k 17 % trop petit, sans geste pour en sortir)", not fausses, fausses[:4])

print("\n=== 7. Mutations : chaque règle retirée fait rougir son contrôle")
e_rien, e_cote, e_per = (REP[k][0]["etat"] for k in ("rien sous l'assise d'un sondage", "terrain sous l'assise", "couches qui ne résument plus l'essai"))


def etat_de(e):
    p_ = M.page_resultats(e)
    return p_["statut"], p_["reserves"], p_["blocs"][1]["lignes"][0][2]


with mute(M, "_sur_k_calcules", lambda res: res):
    p = M.page_resultats(e_rien)
    chk(f"mutation « le zéro compté dans le zonage » : « {p['blocs'][1]['lignes'][0][2]} », « {M.calculer(e_rien['fondations'][0])['res']['enveloppe']['libelle']} »",
        p["blocs"][1]["lignes"][0][2] == "0,00–22,64 MN/m³" and M.calculer(e_rien["fondations"][0])["res"]["enveloppe"]["libelle"] == "Enveloppe tous sondages")
with mute(M, "_graves", lambda f_, res: []):
    chk("mutation « pas de liste des messages graves » : les huit notes redeviennent « Consultation », sans réserve",
        all(etat_de(r_["etat"])[:2] == ("Consultation", []) for r_, _p in REP.values()), [etat_de(r_["etat"])[:2] for r_, _p in REP.values()])
with mute(M.SR, "_k_lus", lambda res, pos: [r_ for r_ in res["resultats"] if r_["zones"][pos]["k_haut_MNm3"] > 0]), mute(M, "_sur_k_calcules", lambda res: res):
    chk("mutation « une seule borne suffit » : k = 2,83 à 15,44 pour l'ensemble", M.page_resultats(deux_["etat"])["k"][0] < 3.0, M.page_resultats(deux_["etat"])["k"])
ecart_ = M.SE._ecart_tableau
with mute(M.SE, "_ecart_tableau", lambda f1_, s1_: ecart_(f1_, s1_) if s1_["import"] is None else None):
    chk("mutation « un essai à l'aperçu ne se mesure pas » : « Redécouper » cliqué, la réserve tombe", M.page_resultats(apres["etat"])["reserves"] == [], M.page_resultats(apres["etat"])["reserves"])
sans_mesures = json.dumps
with mute(json, "dumps", lambda x, **k: sans_mesures(x[:-1] if isinstance(x, list) and len(x) == 6 and isinstance(x[-1], list) else x, **k)):
    s_["points"] = [[z_, q_ * 1.7, fs_] for z_, q_, fs_ in s_["points"]]
    m1 = M.SE._ecart_tableau(f_, s_)
    s_["points"] = [[z_, q_ * (0.4 if z_ > f_["D"] + 1.0 else 1.0), fs_] for z_, q_, fs_ in s_["points"]]
    chk("mutation « l'écart gardé sans les mesures » : le second essai prend l'écart du premier", M.SE._ecart_tableau(f_, s_) == m1)
with mute(M.Q, "au_cm", lambda z_: round(z_, 2)):
    e_ = M.nouvel_etat()
    for c_, v_ in ((["B"], "0,8"), (["L"], "0,8"), (["D"], "1,5"), (["sondages", "0", "colle"], "Profondeur (m);qc (MPa)\n" + "\n".join(f"{0.25 * i:.2f};{12.0 if i <= 12 else 0.6}" for i in range(1, 41)).replace(".", ",")),
                   (["sondages", "0", "import", "valider"], 1)):
        M.modifier(e_, c_, v_)
    chk("mutation « la limite arrondie au pair » : l'essai à peine versé redevient « ne résument plus l'essai »", any("résument plus" in x for x in M.page_resultats(e_)["reserves"]))
with mute(M, "_hors_sol", lambda f_: []):
    chk("mutation « le terrain sous l'assise ne dit rien » : « Consultation », sans réserve", etat_de(e_cote)[:2] == ("Consultation", []), etat_de(e_cote))
with mute(M.SS, "ECART_ALERTE", 9.0):
    chk("mutation « pas de seuil d'écart » : des couches périmées repassent en « Consultation »", etat_de(e_per)[:2] == ("Consultation", []), etat_de(e_per))
with mute(M.SE, "_avis_mesures", lambda pts: []):
    chk("mutation « mesures non contrôlées » : l'essai en t/m² sans unité repasse en « Consultation »", etat_de(REP["mesures hors de ce qu'un cône mesure"][0]["etat"])[:2] == ("Consultation", []))
chk("après les mutations, les huit notes sont revenues", all(etat_de(r_["etat"])[:2] == ("À compléter", p_["reserves"]) for r_, p_ in REP.values()))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom[:200], "|", str(info)[:500])
sys.exit(1 if KO else 0)
