# -*- coding: utf-8 -*-
"""Garde-corps : le bloc « Fixation » porte l'état que le MOTEUR donne à la fixation (second audit du 23/12/2026, CROI-09).

Le défaut : une pièce refusée (une gorge de 2 mm : sous 3 mm, le cordon ne compte pas, EN 1993-1-8 §4.5.2(2)) perdait sa ligne,
et le bloc prenait la couleur des pièces qui restaient : « Fixation · Conforme · 55 % », en vert, sous un verdict « Calcul
impossible ». Et, hors d'atteinte de l'écran, une règle violée de la soudure (un seul tronçon centré, §4.3.2.2(4) : un tronçon
est exigé à chaque bout) rendait la fixation « nok » sans rendre le garde-corps non conforme.

Ce qui fait foi : la RELATION, balayée sur des fixations refusées, violées et tenues — le bloc est
    « Calcul impossible » (rouge)  quand ``fixation.statut`` est « refus »,
    « Non conforme » (rouge)       quand il est « nok », même sous 100 %,
    la couleur de son plus grand taux sinon ;
et le garde-corps n'est jamais plus favorable que sa fixation.

1. les huit refus du constat, deux de plus (soudé sur un plat ; les deux pièces refusées) ;
2. la relation, sur 60 fixations saisies ;
3. la règle violée sous 100 % : une console murale en Plat 50 × 10 soudée par un tronçon de 40 mm par côté.

MUTATIONS (24/12/2026, dans une copie) : l'état de la fixation retiré du bloc ; la ligne de la pièce refusée retirée ; le statut
« nok » du moteur retiré : chacune fait rougir.

    /usr/bin/python3.12 tests/test_garde_corps_fixation_refusee.py
"""
import html
import itertools
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.chdir(RACINE)

from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import membres as ME  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import garde_corps as G  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:600]}"))


def texte(h):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h or ""))).strip()


def saisir(saisies):
    e = G.nouvel_etat()
    for chemin, valeur in saisies:
        message = G.modifier(e, chemin.split("/"), valeur)
        if message and not isinstance(message, C.Info):
            raise ValueError(f"{chemin} = {valeur!r} refusé : {message}")
    return e


def bloc(rep, nom="Fixation"):
    """(la classe, l'état écrit, les lignes [(texte, état ou taux)]) d'un bloc du résultat, ou None s'il n'y est pas."""
    m = re.search(r'<section class="et-bloc (\w+)[^"]*"(?:(?!</section>).)*?<span class="n">' + nom + r'</span><span class="e">(.*?)</span>(.*?)</section>',
                  rep["resultat"], re.S)
    if not m:
        return None
    lignes = re.findall(r'<div class="el vc[^"]*"[^>]*><div class="l1"><b>(.*?)</b>.*?<span class="(?:pct|et-mot) (\w)"[^>]*>(.*?)</span></div>', m.group(3), re.S)
    return m.group(1), texte(m.group(2)), [(texte(a), n, texte(t)) for a, n, t in lignes]


def rendre(e):
    return ET.verifier(e["cas"][0]), G.resultat(e, avec_optimaux=False)


SOUDURE, PLATINE = ("Soudure", "r", "non vérifiée"), ("Platine et ancrages", "r", "non vérifiés")
GORGE_2 = ("fixation/soudure/a", "2")
REFUS = [
    ("gorge de 2 mm", [GORGE_2], [SOUDURE]),
    ("pénétration partielle de 1 mm", [("fixation/soudure/jonction", "partielle"), ("fixation/soudure/p", "1")], [SOUDURE]),
    ("platine de 60 mm (les ancrages dehors)", [("fixation/platine/bp", "60")], [PLATINE]),
    ("rangées à 145 mm (pince de 2,5 mm)", [("fixation/ancrage/ex", "145")], [PLATINE]),
    ("rangées à 30 mm (les ancrages dans le montant)", [("fixation/ancrage/ex", "30")], [PLATINE]),
    ("latérale, une cheville par rangée", [("fixation/type", "laterale"), ("fixation/ancrage/n_par_rangee", "1")], [PLATINE]),
    ("console murale, gorge de 2 mm", [("geometrie/systeme", "mur"), GORGE_2], [SOUDURE]),
    ("Eurocode, gorge de 2 mm", [("methode/mode", "eurocode"), GORGE_2], [SOUDURE]),
    ("soudé sur un plat, gorge de 2 mm (rien d'autre à vérifier)", [("fixation/type", "soudee"), GORGE_2], [SOUDURE]),
    ("gorge de 2 mm et platine de 60 mm", [GORGE_2, ("fixation/platine/bp", "60")], [SOUDURE, PLATINE]),
]

print("=== 1. Une pièce refusée : le bloc le dit et la nomme ===")
for quoi, saisies, refusees in REFUS:
    r, rep = rendre(saisir(saisies))
    b = bloc(rep)
    calculees = [e for e in r["elements"] if e["cle"] in ("soudure", "ancrage", "platine")]
    chk(f"{quoi} : le bloc « Fixation » est « Calcul impossible », rouge, et nomme la pièce refusée ; les pièces calculées restent (avant : « Conforme », vert)",
        r["fixation"]["statut"] == ET.REFUS and b is not None and b[:2] == ("nok", "Calcul impossible") and b[2][:len(refusees)] == refusees
        and len(b[2]) == len(refusees) + len(calculees) and all(t.endswith("%") for _, _, t in b[2][len(refusees):]), (r["fixation"]["statut"], b))
    fen = re.search(r'id="ck-s1".*?(?=<div class="flyout calcul"|$)', rep["volets"], re.S)
    motifs = [m.split("Refus : ")[-1].split("soudure — ")[-1] for m in r["fixation"]["refus"]]
    lu = texte(fen.group(0)) if fen else ""
    chk(f"{quoi} : « tout le calcul » du bloc porte la pièce refusée et son motif, en entier, « Refus » dans la case du taux (étroite au téléphone)",
        all(n in lu for n, _, _ in refusees) and all(texte(C.symb_math(m)) in lu for m in motifs)
        and fen.group(0).count('<span class="chip r">Refus</span>') == len(refusees), (motifs, lu[:400]))

print("\n=== 2. Le bloc porte l'état du moteur : 60 fixations ===")
fautes, vus = [], set()
for a, (bp, ex), typ, jonction in itertools.product(("2", "2,9", "3", "4", "6"), (("150", "100"), ("60", "100"), ("150", "145"), ("200", "120")),
                                                    ("platine", "soudee", "scellee"), ("angle",)):
    e = saisir([("fixation/type", typ), ("fixation/soudure/jonction", jonction), ("fixation/soudure/a", a), ("fixation/platine/bp", bp), ("fixation/ancrage/ex", ex)])
    r, rep = rendre(e)
    st, b = r["fixation"]["statut"], bloc(rep)
    taux = [x["taux"] for x in r["elements"] if x["cle"] in ("soudure", "ancrage", "platine")]
    vus.add(st)
    if st is None:                                # (scellé : rien à vérifier, pas de bloc)
        attendu = None
    elif st == ET.REFUS:
        attendu = ("nok", "Calcul impossible")
    else:
        niv = "r" if st == ET.NOK else C.niveau(max(taux))
        niv = "v" if niv != "r" and r.get("a_verifier") else niv      # (un garde-corps dont le moteur dit ce qui reste à vérifier)
        attendu = (G.CLASSES_BLOC[niv], f"{C.STATUTS[niv][1]} · {C.pc(C.pct(max(taux)))} %")
    if (b and b[:2]) != attendu or (st in (ET.REFUS, ET.NOK) and r["statut"] in (ET.OK, ET.ATTENTION)):
        fautes.append((a, bp, ex, typ, st, r["statut"], b))
chk("60 fixations (gorge, platine, entraxe, type) : le bloc est l'état de la fixation, le garde-corps n'est jamais plus favorable qu'elle",
    not fautes and {None, ET.REFUS, ET.OK} <= vus, (len(fautes), fautes[:3], vus))

print("\n=== 3. Une règle violée sous 100 % ===")
e = saisir([("geometrie/systeme", "mur")])
e["cas"][0]["fixation"]["console"]["section"] = {"nom": "Plat 50x10"}
e["cas"][0]["fixation"]["soudure"]["troncons"] = {"n": 1, "l": 40.0}      # (un fichier : aucun champ de l'écran ne pose de tronçons)
e = G.normaliser(e)
r, rep = rendre(e)
b = bloc(rep)
s = r["fixation"]["soudure"]
chk("console Plat 50 × 10 soudée par un tronçon centré de 40 mm : la règle est violée, le taux passe, la fixation est « nok »",
    s["regle_violee"] and s["taux"] < 1 and r["taux_max"] < ME.SEUIL_ATTENTION and r["fixation"]["statut"] == ET.NOK, (s["taux"], r["taux_max"], r["fixation"]["statut"]))
chk("… le garde-corps est « nok » (avant : « ok »), et le motif est dans ses messages",
    r["statut"] == ET.NOK and any("un tronçon est exigé à chaque bout" in m for m in r["messages"]), (r["statut"], r["messages"][:2]))
chk("… à l'écran : le verdict et le bloc rouges, « Non conforme », la note aussi (avant : « Conforme 78 % »)",
    re.search(r'<div class="verdict"[^>]*><span class="chip xl r"', rep["resultat"]) and b[0] == "nok" and b[1].startswith("Non conforme · ")
    and (rep["resume"]["niveau"], rep["resume"]["statut"]) == ("r", "Non conforme"), (b, rep["resume"]))
r2, rep2 = rendre(saisir([("geometrie/systeme", "mur")]))
chk("la même console, soudée sur toute sa longueur : ni le garde-corps ni le bloc ne sont rouges (rien d'autre n'a changé)",
    r2["statut"] in (ET.OK, ET.ATTENTION) and bloc(rep2)[0] in ("ok", "warn"), (r2["statut"], bloc(rep2)))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
