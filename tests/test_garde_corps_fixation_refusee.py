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

1. les huit refus du constat, trois de plus (soudé sur un plat ; les deux pièces refusées ; une gorge nulle) ;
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
    """(la classe et le mot du VERDICT, dit en tête ; les lignes [(nom, niveau, taux — ou l'état écrit d'une pièce refusée)]) du groupe ``nom``
    du tableau des résultats, ou None s'il n'y est pas.
    (25/12/2026 — la suite SUIT : l'écran refait n'a plus d'état par bloc, « Conforme · 55 % » ; le verdict se dit UNE fois, en tête, et le groupe
    garde ses lignes, toutes sur la même grille — une pièce refusée y porte « — » à la place du taux et « Non vérifiée » dessous.)"""
    m = re.search(r'<section class="gc-grp" data-theme="\d"><div class="gc-gh"><span>' + nom + r'</span>(.*?)</section>', rep["resultat"], re.S)
    if not m:
        return None
    v = re.search(r'<span class="vd (\w+)"[^>]*>.*?</i>([^<]+)</span>', rep["resultat"], re.S)
    lignes = re.findall(r'<div class="el gcl[^"]*"[^>]*><b class="n">(.*?)</b><span class="s">.*?</span><span class="pct (\w)"[^>]*>(.*?)</span><span class="k">(.*?)</span>',
                        m.group(1), re.S)
    return v.group(1), texte(v.group(2)), [(texte(a), n, texte(k).lower() if texte(t) == "—" else texte(t)) for a, n, t, k in lignes]


def sous_le_verdict(rep):
    """Le texte des lignes rouges dites sous le verdict (les motifs d'un refus, une règle violée)."""
    return " ⏐ ".join(texte(x) for x in re.findall(r'<div class="et-avis grave">(.*?)</div>', rep["resultat"], re.S))


def rendre(e):
    return ET.verifier(e["cas"][0]), G.resultat(e, avec_optimaux=False)


# (25/12/2026 — la suite SUIT, et l'écran y a gagné : la platine refusée s'écrivait sur UNE ligne, « Platine et ancrages », au nom coupé dans la
#  colonne des noms et posée AVANT la soudure. Le tableau garde désormais ses lignes et leur ordre — la soudure, les ancrages, la platine —, chacune
#  avec sa pièce ; « tout le calcul » garde une ligne par BLOC refusé, qui porte le motif.)
SOUDURE, PLATINE = "Soudure", "Platine et ancrages"
LIGNES_REFUSEES = {SOUDURE: [("Soudure", "r", "non vérifiée")], PLATINE: [("Ancrages", "r", "non vérifiés"), ("Platine", "r", "non vérifiée")]}
PIECES = {"soudure": "Soudure", "ancrage": "Ancrages", "platine": "Platine"}
ORDRE = ["Soudure", "Ancrages", "Platine"]


def pieces(rep, nom="Fixation"):
    """[(nom, pièce)] des lignes du groupe : ce qui s'écrit à côté du nom (la gorge, les ancrages, la platine)."""
    m = re.search(r'<section class="gc-grp" data-theme="\d"><div class="gc-gh"><span>' + nom + r'</span>(.*?)</section>', rep["resultat"], re.S)
    return [(texte(a), texte(s)) for a, s in re.findall(r'<b class="n">(.*?)</b><span class="s">(.*?)</span>', m.group(1), re.S)] if m else []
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
    # (01/01/2027 — TROUVÉ en relisant les messages que la note doit dire : sans gorge, la réduction d'un cordon long divisait par zéro, l'écran ne
    #  montrait plus que « float division by zero »)
    ("latérale, gorge nulle", [("fixation/type", "laterale"), ("fixation/soudure/a", "0")], [SOUDURE]),
]

print("=== 1. Une pièce refusée : le bloc le dit et la nomme ===")
for quoi, saisies, refusees in REFUS:
    r, rep = rendre(saisir(saisies))
    b = bloc(rep)
    calculees = [e for e in r["elements"] if e["cle"] in ("soudure", "ancrage", "platine")]
    attendues = [x for k in refusees for x in LIGNES_REFUSEES[k]]
    noms = sorted([n for n, _, _ in attendues] + [PIECES[e["cle"]] for e in calculees], key=ORDRE.index)
    chk(f"{quoi} : le verdict est « Calcul impossible », rouge ; le groupe « Fixation » garde ses lignes dans l'ordre (la soudure, les ancrages, la platine), "
        "chaque pièce refusée y porte « — » et « non vérifiée », les pièces calculées restent, à leur taux (avant : « Conforme », vert)",
        r["fixation"]["statut"] == ET.REFUS and b is not None and b[:2] == ("r", "Calcul impossible") and [n for n, _, _ in b[2]] == noms
        and [x for x in b[2] if x[1] == "r" and x[2].startswith("non vérifié")] == attendues
        and all(t.endswith("%") for n, _, t in b[2] if n not in {y[0] for y in attendues}), (r["fixation"]["statut"], b, noms))
    chk(f"{quoi} : chaque ligne refusée dit sa pièce (la gorge, les ancrages, la platine saisis), comme la ligne calculée la dirait",
        all(p for n, p in pieces(rep) if n in {y[0] for y in attendues}) and [n for n, _ in pieces(rep)] == noms, pieces(rep))
    fen = re.search(r'id="ck-s1".*?(?=<div class="flyout calcul"|$)', rep["volets"], re.S)
    motifs = [m.split("Refus : ")[-1].split("soudure — ")[-1] for m in r["fixation"]["refus"]]
    lu = texte(fen.group(0)) if fen else ""
    haut = sous_le_verdict(rep)
    chk(f"{quoi} : « tout le calcul » du bloc porte la pièce refusée et son motif, en entier, « Refus » dans la case du taux (étroite au téléphone) ; "
        "chaque motif se lit aussi sous le verdict, en rouge, une fois (aucun n'attend au pied du résultat)",
        all(n in lu for n in refusees) and all(texte(C.symb_math(m)) in lu for m in motifs)
        and all(texte(C.symb_math(m))[1:] in haut and texte(rep["resultat"]).count(texte(C.symb_math(m))[1:]) == 1 for m in motifs)
        and haut.count("⏐") == len(motifs) - 1 and "Refus :" not in texte(rep["resultat"])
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
    # (25/12/2026 — la suite SUIT) plus d'état par bloc : le VERDICT de tête n'est jamais plus favorable que la fixation, et chaque ligne du
    # groupe porte le taux et le niveau de SA pièce (ceux du moteur) — une pièce refusée, « — » et « non vérifiée »
    if st is None:                                # (scellé : rien à vérifier, pas de groupe)
        juste = b is None
    elif st == ET.REFUS:
        juste = b is not None and b[:2] == ("r", "Calcul impossible") and any(n == "r" and x.startswith("non vérifié") for _, n, x in b[2])
    else:
        juste = (b is not None and [(n, x) for _, n, x in b[2]] == [(C.niveau(x), texte(C._taux_txt(C.pct(x))[0])) for x in taux]
                 and (st != ET.NOK or b[:2] == ("r", "Non conforme")) and (b[0] != "p" or not r.get("a_verifier")))
    if not juste or (st in (ET.REFUS, ET.NOK) and r["statut"] in (ET.OK, ET.ATTENTION)):
        fautes.append((a, bp, ex, typ, st, r["statut"], b))
chk("60 fixations (gorge, platine, entraxe, type) : le verdict n'est jamais plus favorable que la fixation, chaque ligne du groupe porte le taux et le niveau de sa pièce",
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
# (25/12/2026 — la suite SUIT, et l'écran y a gagné : « Non conforme » sans qu'aucune ligne ne dépasse 100 % ne disait pas pourquoi, sauf au pied du
#  résultat ; la règle violée se lit désormais sous le verdict, en rouge, une seule fois)
chk("… à l'écran : le verdict rouge, « Non conforme », la règle violée dite sous lui — aucune ligne du tableau ne dépasse 100 % ; la note aussi (avant : « Conforme 78 % »)",
    b[:2] == ("r", "Non conforme") and "un tronçon est exigé à chaque bout de la pièce" in sous_le_verdict(rep) and all(n != "r" for _, n, _ in b[2])
    and texte(rep["resultat"]).count("un tronçon est exigé à chaque bout de la pièce") == 1
    and (rep["resume"]["niveau"], rep["resume"]["statut"]) == ("r", "Non conforme"), (b, rep["resume"], sous_le_verdict(rep)))
r2, rep2 = rendre(saisir([("geometrie/systeme", "mur")]))
chk("la même console, soudée sur toute sa longueur : ni le verdict ni une ligne ne sont rouges, rien n'est dit en rouge sous le verdict (rien d'autre n'a changé)",
    r2["statut"] in (ET.OK, ET.ATTENTION) and bloc(rep2)[0] in ("p", "f", "v") and all(n != "r" for _, n, _ in bloc(rep2)[2]) and not sous_le_verdict(rep2),
    (r2["statut"], bloc(rep2)))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
