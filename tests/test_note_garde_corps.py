# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Garde-corps » sur le site (api_web/garde_corps.telecharger → api_web/note_cas.py → le générateur A3,
``acier/garde_corps/note.generer_document``), vérifiée en Python ordinaire.

- ce que les trois notes faites de cas ont en commun (``note_cas_outils.controles``) : un PDF A3 — la garde, le récapitulatif à
  plusieurs garde-corps, les pages de chacun —, l'identification, le routeur et ses refus, les mutations, le navigateur ;
- PARITÉ avec l'écran du site, cas par cas : le calcul que la note refait (``Calcul``) rend les taux, statuts, gouvernants et
  profils du moteur de l'écran ; le verdict, chaque taux et chaque profil du tableau Résultat, chaque résultat des fenêtres de
  calcul s'écrivent dans les pages du cas ; la masse d'acier s'y écrit comme à l'écran (« 24 kg » ; trouvé le 01/01/2027 par la garde
  des nombres : « 23,597 kg »). La note écrit un taux à une décimale ; l'écran, à l'entier, sans quitter sa bande de couleur
  (94,57 % → « 94 % »).

Ce que dit la page, ses dessins et ses variantes : tests/test_garde_corps_note.py.

    python3 tests/test_note_garde_corps.py
"""
import copy
import html
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

import note_cas_outils as O  # noqa: E402
from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import note as NT  # noqa: E402
from acier.note_a3 import composer as CO  # noqa: E402
from acier.note_a3.developpement import unites  # noqa: E402
from acier.profiles.designation import ecrite  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import garde_corps as G  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def faire(*saisies):
    """Une note construite par les saisies de l'écran (sur le garde-corps OUVERT) ; ``"+"`` ajoute un garde-corps."""
    e = G.nouvel_etat()
    for ch, v in saisies:
        if ch == "+":
            G.gerer_elements(e, "ajouter")
            continue
        m = G.modifier(e, ch, v)
        assert m is None, (ch, v, m)
    return G.normaliser(e)


MULTI = "trois garde-corps (dont un NON CONFORME, H = 1600)"
ETATS = {
    "neuve (un garde-corps)": faire(),
    MULTI: faire((["nom"], "G1 Terrasse"), ("+", None), (["nom"], "G2 Lisses"), (["type"], "lisses"), (["geometrie", "H"], 1100),
                 ("+", None), (["nom"], "G3 Haut"), (["geometrie", "H"], 1600)),
    "fixation latérale, Eurocode": faire((["nom"], "Nez de dalle"), (["fixation", "type"], "laterale"), (["methode", "mode"], "eurocode")),
    "consoles au mur, puis main courante de mur à mur": faire(
        (["type"], "murale"), ("+", None), (["type"], "main_courante"), (["geometrie", "debut"], "mur"), (["geometrie", "fin"], "mur")),
    "panneau en L, foules (C5) : NON CONFORME": faire((["type"], "panneau"), (["geometrie", "forme"], "L"), (["charges", "categorie"], "C5")),
    "bords de bande : 94,57 % et 100,009 %": faire((["geometrie", "H"], 1340), ("+", None), (["geometrie", "H"], 1378)),
    "U avec cumul, puis L à montant soudé": faire(
        (["nom"], "U cumul"), (["geometrie", "forme"], "U"), (["charges", "cumul"], True), ("+", None), (["nom"], "L soudé"),
        (["geometrie", "forme"], "L"), (["fixation", "type"], "soudee")),
}
INFOS = {"nom": "Terrasse", "chantier": "Résidence Les Tilleuls", "indice": "B", "date": "01/02/2026"}
NOTES, DEBUTS = O.controles(chk, G, ETATS, MULTI, INFOS, lambda e, c: NT.Calcul(e, c).titre())

# la parité avec l'écran du site
STATUT_ECRAN = {ET.OK: "p", ET.ATTENTION: "f", ET.NOK: "r"}
serre = lambda t: re.sub(r"[\s_·]", "", O.norm(unites(t)))  # noqa: E731 — un texte sans ses blancs, ses points de produit ni ses indices marqués
ecarts, bords, n_cas, n_fx, n_lignes = [], set(), 0, 0, 0
for nom, e in ETATS.items():
    tx = O.pages(NOTES[nom], brut=True)
    for i, c in enumerate(e["cas"]):
        n_cas += 1
        ei = copy.deepcopy(e)
        ei["actif"] = i
        r = G.resultat(ei)
        site, calc = ET.verifier(ei["cas"][i]), NT.Calcul(ei, ei["cas"][i])
        cle = lambda x: (x["statut"], x["taux_max"], (x.get("gouvernant") or {}).get("libelle"),  # noqa: E731
                         [(el["cle"], el["libelle"], el["taux"], el["statut"]) for el in x.get("elements", [])])
        if cle(site) != cle(calc.res):
            ecarts.append((nom, i, "calcul", cle(site)[:3], cle(calc.res)[:3]))
        d0, n = DEBUTS[nom][i]
        p = O.norm(" ".join(tx[d0:d0 + n]))
        # le verdict : le mot de l'écran, sa couleur, le taux maximal, ce qui gouverne (sa ligne du tableau porte le filet)
        v, t = O.verdict(r["resultat"]), site["taux_max"]
        attendu_v = "v" if site["statut"] != ET.NOK and site["a_verifier"] else STATUT_ECRAN[site["statut"]]
        if v is None or v[0] != attendu_v or calc.statut()[0] not in p or f"η max {CO.taux(t, t <= 1.0)}" not in p or (attendu_v == "v") != ("À VÉRIFIER" in p):
            ecarts.append((nom, i, "verdict", v, calc.statut(), t))
        rang = [k for k, el in enumerate(site["elements"]) if el["cle"] == site["gouvernant"]["cle"]]
        if O.lignes_gouvernantes(r["resultat"]) != rang or calc.gouvernant() not in p:
            ecarts.append((nom, i, "gouvernant", O.lignes_gouvernantes(r["resultat"]), rang, calc.gouvernant()))
        # chaque ligne du tableau Résultat : son taux, son profil
        lignes = O.lignes_resultat(r["resultat"])
        if len(lignes) != len(site["elements"]):
            ecarts.append((nom, i, "lignes", len(lignes), len(site["elements"])))
        for (nom_l, piece, niv, txt), el in zip(lignes, site["elements"]):
            n_lignes += 1
            if not O.present(CO.taux(el["taux"], el["taux"] <= 1.0), p) or niv != C.niveau(el["taux"]) or txt != f"{C.pct(el['taux'])} %":
                ecarts.append((nom, i, nom_l, txt, el["taux"]))
            if txt != f"{el['taux'] * 100:.0f} %":
                bords.add((txt, CO.taux(el["taux"], el["taux"] <= 1.0)))
            if el["cle"] in ET.ROLES and ecrite(piece) not in p:
                ecarts.append((nom, i, nom_l, "profil", piece))
        # la masse, telle que l'écran l'écrit
        masse = re.search(r"Masse de l'acier\D*([\d\s]+)kg", html.unescape(re.sub(r"<[^>]+>", " ", r["resultat"])))
        if not masse or f"Masse indicative de l'acier : {O.norm(masse[1]).strip()} kg" not in p:
            ecarts.append((nom, i, "masse", masse and masse[1], site.get("masse")))
        # chaque résultat des fenêtres de calcul
        colle = serre(p)
        for fx, res in O.resultats_fenetres(r["volets"]):
            n_fx += 1
            # (le chapitre des limites met leur unité en tête de colonne ; la comparaison du k du bureau à l'Eurocode reste à l'écran)
            lu = re.sub(r"\s*N/mm²$", "", res) if re.match(r"[ |]*[στ](adm|lim)\b", fx) else res
            if t > 1.0 and O.norm(res) == "100,0 %":               # (un refus au bord : la note n'écrit jamais « 100,0 % »)
                lu = CO.taux(t, False)
            if serre(lu) not in colle and "k équivalent" not in fx:
                ecarts.append((nom, i, "fenêtre", res, fx[:80]))
chk(f"parité : {n_cas} garde-corps, {n_lignes} lignes du résultat, {n_fx} résultats des fenêtres de calcul — la note écrit les taux, "
    "statuts, gouvernants, profils, efforts, formules et masse de l'écran", not ecarts and n_cas >= 11 and n_fx >= 400, ecarts[:6])
chk("en bord de bande, l'écran tient sa couleur et la note écrit le taux, jamais « 100,0 % » au-delà de 100 : 94,57 % et 100,009 %",
    bords == {("94 %", "94,6 %"), ("101 %", "100,1 %")}, bords)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
