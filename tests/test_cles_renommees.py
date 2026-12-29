# -*- coding: utf-8 -*-
"""UNE GRANDEUR, UN NOM — la table des clés d'état renommées (migration, étape 4-B, 29/12/2026 ;
docs/site/MIGRATION_ETAPE_4.md § 7).

Ce jour-là, des clés d'état de cinq modules ont changé de NOM, jamais de valeur, pour qu'une grandeur porte le même nom
partout : ``beton`` (la classe du béton), ``bois`` (celle d'un bois), ``fyk`` (l'acier d'armature), ``classe_boulon``, et,
dans les assemblages, ``nuance_…``, ``profil_…``, ``gamma_…`` écrits en entier.

Une note enregistrée AVANT porte les anciens noms. ``api_web.routeur.RENOMMAGES`` les donne — LA table, la seule — et
``renommer`` la lit avant chaque ``normaliser`` d'un état REÇU. Sans elle (mesuré au point 3) : Maturité, Données béton et
la poutre en bois REFUSENT la note (« clé inconnue ») ; un assemblage et un garde-corps, eux, reprennent la valeur d'USINE
sans un mot — une poutre S235 relue S355, un ancrage de classe 4.6 relu 8.8 : non conservatif.

1. la table : chaque ligne nomme une clé qui existe (le nom d'aujourd'hui est dans l'état d'usine, celui d'avant n'y est
   plus), sans chaîne ni collision ; le document la recopie ligne pour ligne ;
2. une note d'avant s'ouvre comme la même note d'aujourd'hui : la réponse ENTIÈRE est égale, sur des valeurs hors usine ;
   et des notes d'avant ÉCRITES À LA MAIN — le seul relevé des anciens noms qui ne vienne pas de la table — sont relues
   sous les noms d'aujourd'hui, avec leurs valeurs ; la table lue à l'envers (``tests/noms_d_avant.py``) les rend telles quelles ;
3. chaque ligne porte : retirée, la note d'avant ne s'ouvre plus pareil — refusée, ou relue à la valeur d'usine ;
4. ``renommer`` : le nom d'aujourd'hui garde SA valeur, un état abîmé est rendu tel quel, rien d'autre n'est touché ;
5. les trois lectures d'un état reçu — le calcul, le fichier à télécharger, l'envoi — passent par la table ;
6. un libellé ne se tire pas du NOM d'une clé : l'écran des assemblages écrit γM0, γM2,net… — trouvé par les photos figées.

    /usr/bin/python3.12 tests/test_cles_renommees.py
"""
import copy
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.chdir(RACINE)

from api_web import assemblages as A  # noqa: E402
from api_web import registre  # noqa: E402
from api_web import routeur as R  # noqa: E402
import noms_d_avant as NA  # noqa: E402  (la table lue à l'envers : la même note, écrite comme avant)
from noms_d_avant import d_avant as avant, lignes, noeuds  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:500]}]" if info and not cond else ""), flush=True)


def req(**k):
    return json.loads(R.traiter(json.dumps(k)))


def sans(module, chemin):
    """La table SANS la ligne ``chemin`` (le défaut planté du point 3) ; rend de quoi la remettre."""
    table = R.RENOMMAGES[module]
    R.RENOMMAGES[module] = {c: n for c, n in table.items() if c != chemin}
    return table


TYPES = A.ordre()                     # les configurations d'assemblage, dans l'ordre de l'écran
USINE = {m: registre.module(m).nouvel_etat() for m in R.RENOMMAGES}
USINE["assemblages"] = dict(USINE["assemblages"], assemblages=[A.nouvel_assemblage(c) for c in TYPES])
N_LIGNES = sum(len(t) for t in R.RENOMMAGES.values())

# ====================================================================== 1. la table
print("=== la table ===")
chk(f"la table : {N_LIGNES} lignes, dans {len(R.RENOMMAGES)} modules du registre ; chaque chemin finit par la clé d'avant, chaque nom est un mot simple",
    all(registre.module(m) is not None for m in R.RENOMMAGES)
    and all(re.fullmatch(r"(?:\w+|\*)(?:/(?:\w+|\*))*/\w+", c) and re.fullmatch(r"\w+", n) for t in R.RENOMMAGES.values() for c, n in t.items()),
    R.RENOMMAGES)

absents = [(m, c) for m in R.RENOMMAGES for parents, _, nom, c in lignes(m) if not any(nom in n for n in noeuds(USINE[m], parents))]
restes = [(m, c) for m in R.RENOMMAGES for parents, cle, _, c in lignes(m) if any(cle in n for n in noeuds(USINE[m], parents))]
chk(f"chaque nom d'aujourd'hui se lit dans l'état d'usine de son module, à sa place (les {len(TYPES)} configurations d'assemblage réunies) ; "
    "aucun nom d'avant n'y est resté", not absents and not restes, {"absents": absents, "restés": restes})

heurts = []
for m in R.RENOMMAGES:
    par_parent = {}
    for parents, cle, nom, c in lignes(m):
        par_parent.setdefault("/".join(parents), []).append((cle, nom))
    for parent, paires in par_parent.items():
        avants, apres = [a for a, _ in paires], [n for _, n in paires]
        if len(set(apres)) != len(apres) or set(avants) & set(apres):
            heurts.append((m, parent, paires))
chk("ni chaîne ni collision : sous un même parent, deux clés d'avant ne prennent pas le même nom, et aucun nom d'aujourd'hui n'est une clé d'avant",
    not heurts, heurts)

DOC = "docs/site/MIGRATION_ETAPE_4.md"
with open(os.path.join(RACINE, DOC), encoding="utf-8") as fh:
    texte = fh.read()
section = texte[texte.index("\n## 7. "):texte.index("\n## 8. ")]
ecrites = [(m, c, n) for m, c, n in re.findall(r"^\| (\w+) \| `([^`]+)` \| `([^`]+)` \|", section, re.M)]
attendues = [(m, c, n) for m, t in R.RENOMMAGES.items() for c, n in t.items()]
chk(f"le document ({DOC}, § 7) recopie la table ligne pour ligne : {N_LIGNES} lignes, les mêmes, dans le même ordre",
    ecrites == attendues, {"en trop dans le document": [x for x in ecrites if x not in attendues], "absentes du document": [x for x in attendues if x not in ecrites]})


# ====================================================================== 2. une note d'avant s'ouvre comme celle d'aujourd'hui
print("=== une note d'avant s'ouvre comme la même note d'aujourd'hui ===")


def poser(etat, poses):
    for chemin, cle, valeur in poses:
        for n in noeuds(etat, chemin.split("/")):
            n[cle] = valeur
    return etat


# (des valeurs HORS USINE : une valeur d'usine reprise en silence se verrait ; l'ancrage en boulons, pour que sa classe compte)
HORS_USINE = {"age": [("coulages/*", "beton", "C40/50")],
              "donnees_beton": [("consultations/*/classes", "beton", "C40/50"), ("consultations/*/aciers", "fyk", 400)],
              "bois": [("poutres/*", "bois", "C30")],
              "garde_corps": [("cas/*/fixation/ancrage", "type", "boulon"), ("cas/*/fixation/ancrage", "classe_boulon", "4.6")]}


def autre(cfg, cle, valeur):
    """Une valeur admise pour la saisie ``cle`` d'un assemblage, autre que celle d'usine : le profilé SUIVANT de la liste (la
    géométrie reste voisine), la première autre option d'un menu (S235 pour une nuance d'usine S355, 4.6 pour un boulon 8.8 :
    le sens où l'usine reprise serait NON conservative), 0,05 de plus pour un coefficient."""
    champ = cfg.E.CHAMPS[cle]
    if champ["t"] != "s":
        return round(float(valeur) + 0.05, 2)
    options = [o for o in champ["o"] if o != "Personnalisé"]
    if cle.startswith("profil_"):
        return options[(options.index(valeur) + 1) % len(options)]
    return next(o for o in options if o != valeur)


NOMS_ASM = [nom for parents, _, nom, _ in lignes("assemblages") if len(parents) == 3]        # les saisies ; « elems » à part
AUJOURDHUI, REFERENCE, POSES = {}, {}, {}
for m, poses in HORS_USINE.items():
    REFERENCE[m] = req(module=m, etat=poser(copy.deepcopy(USINE[m]), poses))
    AUJOURDHUI[m] = REFERENCE[m].get("etat")
    POSES[m] = [(n, cle, valeur) for chemin, cle, valeur in poses for n in noeuds(AUJOURDHUI[m] or {}, chemin.split("/"))]
for cle_type in TYPES:
    cfg = A.CONFIGS[cle_type]
    el = A.nouvel_assemblage(cle_type)
    v = el["values"]
    v.update({k: autre(cfg, k, v[k]) for k in NOMS_ASM if k in v})
    if "elems" in v:
        v["elems"] = [dict(e, profil="HEB 320") for e in v["elems"]]
    m = f"assemblages/{cle_type}"
    REFERENCE[m] = req(module="assemblages", etat={"version": 1, "assemblages": [el], "actif": 0})
    AUJOURDHUI[m] = REFERENCE[m].get("etat")
    lus = ((AUJOURDHUI[m] or {}).get("assemblages") or [{}])[0].get("values") or {}
    POSES[m] = [(lus, k, v[k]) for k in NOMS_ASM if k in v] + [(e, "profil", "HEB 320") for e in lus.get("elems") or []]

mal_posees = [(m, cle, valeur, n.get(cle)) for m, ps in POSES.items() for n, cle, valeur in ps if n.get(cle) != valeur]
chk(f"les notes d'aujourd'hui : {len(REFERENCE)} notes calculées sans refus ni message ({len(HORS_USINE)} modules, {len(TYPES)} configurations d'assemblage), "
    f"leurs {sum(len(p) for p in POSES.values())} valeurs hors usine relues telles que posées",
    all(r.get("ok") is True and not r.get("message") and not r.get("erreur") for r in REFERENCE.values()) and not mal_posees
    and all(POSES.values()), {"refus": [(m, r.get("erreur") or r.get("message")) for m, r in REFERENCE.items() if r.get("ok") is not True or r.get("message")],
                               "mal posées": mal_posees})


def module_de(m):
    return m.split("/")[0]


VIEILLES = {m: avant(module_de(m), e) for m, e in AUJOURDHUI.items() if e}
traduites = sum(sum(cle in n for parents, cle, _, _ in lignes(module_de(m)) for n in noeuds(e, parents)) for m, e in VIEILLES.items())
chk(f"les mêmes notes, enregistrées AVANT : {traduites} clés y portent leur ancien nom, plus aucune le nom d'aujourd'hui",
    traduites == sum(len(p) for p in POSES.values()) - 1                       # (« type » de l'ancrage : posé, pas renommé)
    and not any(nom in n for m, e in VIEILLES.items() for parents, _, nom, _ in lignes(module_de(m)) for n in noeuds(e, parents)), traduites)

differentes = [m for m, e in VIEILLES.items() if req(module=module_de(m), etat=copy.deepcopy(e)) != REFERENCE[m]]
chk(f"chacune des {len(VIEILLES)} notes d'avant rend la réponse ENTIÈRE de la note d'aujourd'hui — l'état, le résultat, les dessins, les messages",
    len(VIEILLES) == len(REFERENCE) and not differentes, differentes)

# (des notes d'avant ÉCRITES ICI, à la main : le seul relevé des anciens noms qui ne vienne ni de la table ni du document —
#  une ligne retirée des deux à la fois rougit encore ici. [(module, la note d'avant, [(parents, {nom d'aujourd'hui: valeur})])])
A_LA_MAIN = [
    ("age", {"version": 2, "coulages": [{"classe": "C40/50"}]}, [("coulages/*", {"beton": "C40/50"})]),
    ("donnees_beton", {"version": 1, "consultations": [{"classes": {"classe": "C40/50"}, "aciers": {"nuance": 400}}]},
     [("consultations/*/classes", {"beton": "C40/50"}), ("consultations/*/aciers", {"fyk": 400})]),
    ("bois", {"version": 2, "poutres": [{"classe": "C30"}]}, [("poutres/*", {"bois": "C30"})]),
    ("garde_corps", {"version": 3, "cas": [{"fixation": {"ancrage": {"type": "boulon", "classe": "4.6"}}}]},
     [("cas/*/fixation/ancrage", {"classe_boulon": "4.6"})]),
    ("assemblages", {"version": 1, "assemblages": [{"type": "doubles_cornieres", "values": {
        "classe": "10.9", "nu_P": "S235", "nu_S": "S275", "nu_C": "S235", "prof_P": "HEA 450", "prof_S": "HEA 320", "g_M0": 1.05, "g_M2": 1.3,
        "g_M2n": 1.3, "g_M3": 1.3, "g_M3s": 1.15}}]},
     [("assemblages/*/values", {"classe_boulon": "10.9", "nuance_P": "S235", "nuance_S": "S275", "nuance_C": "S235", "profil_P": "HEA 450",
                                "profil_S": "HEA 320", "gamma_M0": 1.05, "gamma_M2": 1.3, "gamma_M2n": 1.3, "gamma_M3": 1.3, "gamma_M3s": 1.15})]),
    ("assemblages", {"version": 1, "assemblages": [{"type": "plat_ame", "values": {"nu_pl": "S235", "g_M1": 1.05}}]},
     [("assemblages/*/values", {"nuance_pl": "S235", "gamma_M1": 1.05})]),
    ("assemblages", {"version": 1, "assemblages": [{"type": "platine_about", "values": {"g_Mu": 1.15}}]}, [("assemblages/*/values", {"gamma_Mu": 1.15})]),
    ("assemblages", {"version": 1, "assemblages": [{"type": "eclisses", "values": {"nu_w": "S275", "nu_s": "S275", "nu_i": "S275"}}]},
     [("assemblages/*/values", {"nuance_w": "S275", "nuance_s": "S275", "nuance_i": "S275"})]),
    ("assemblages", {"version": 1, "assemblages": [{"type": "platine_beton", "values": {
        "nu_c": "S235", "prof_c": "HEB 320", "g_Mc": 1.55, "g_c": 1.55, "elems": [{"type": "Profilé en I ou H", "prof": "HEB 320"}]}}]},
     [("assemblages/*/values", {"nuance_c": "S235", "profil_c": "HEB 320", "gamma_Mc": 1.55, "gamma_c": 1.55}), ("assemblages/*/values/elems/*", {"profil": "HEB 320"})]),
]


def cles_d_avant(x, parents=()):
    """{(chemin des parents, clé)} de tout ce qu'une note écrite à la main porte (« * » : un élément de liste)."""
    if isinstance(x, list):
        return {c for e in x for c in cles_d_avant(e, parents + ("*",))}
    if isinstance(x, dict):
        return {("/".join(parents), k) for k in x} | {c for k, v in x.items() for c in cles_d_avant(v, parents + (k,))}
    return set()


a_la_main = {(m, f"{parent}/{cle}") for m, note, _ in A_LA_MAIN for parent, cle in cles_d_avant(note)}
mal_relues = []
for m, note, attendus in A_LA_MAIN:
    rep = req(module=m, etat=copy.deepcopy(note))
    for parents, valeurs in attendus:
        ns = noeuds(rep.get("etat") or {}, parents.split("/"))
        if rep.get("ok") is not True or rep.get("message") or not ns or any(n.get(k) != v for n in ns for k, v in valeurs.items()):
            mal_relues.append((m, parents, rep.get("erreur") or rep.get("message") or [{k: n.get(k) for k in valeurs} for n in ns]))
chk(f"des notes d'avant ÉCRITES À LA MAIN ({len(A_LA_MAIN)} notes) : elles portent les {N_LIGNES} clés d'avant de la table, toutes, et chacune est relue sous son "
    "nom d'aujourd'hui avec SA valeur — sans refus ni message",
    {(m, c) for m, t in R.RENOMMAGES.items() for c in t} <= a_la_main and not mal_relues
    and sum(len(v) for _, _, attendus in A_LA_MAIN for _, v in attendus) == N_LIGNES,
    {"hors des notes écrites à la main": sorted({(m, c) for m, t in R.RENOMMAGES.items() for c in t} - a_la_main), "mal relues": mal_relues})

# (la table lue À L'ENVERS — tests/noms_d_avant.py, par quoi le gel de parité, qui ne se refait pas, reçoit les saisies sous les
#  noms qu'il a figés : l'aller par le routeur puis le retour par elle rendent chaque note écrite à la main TELLE QUELLE)
retours = [m for m, note, _ in A_LA_MAIN if avant(m, R.renommer(m, copy.deepcopy(note))) != note]
chk(f"la table lue à l'envers (tests/noms_d_avant.py) : l'aller et le retour rendent telles quelles les {len(A_LA_MAIN)} notes écrites à la main ; une clé "
    "reprend son nom d'avant À SA PLACE ; les saisies d'un assemblage se lisent seules, ses éléments compris, et un champ non renommé garde son nom",
    not retours and list(avant("bois", {"poutres": [{"nom": "x", "bois": "C24", "L": 4.0}]})["poutres"][0]) == ["nom", "classe", "L"]
    and NA.saisies_d_avant({"gamma_M0": 1.0, "elems": [{"profil": "HEB 320", "h": 3}], "h_p": 3}) == {"g_M0": 1.0, "elems": [{"prof": "HEB 320", "h": 3}], "h_p": 3}
    and [NA.champ_d_avant(k) for k in ("nuance_P", "classe_boulon", "h_p", "profil")] == ["nu_P", "classe", "h_p", "profil"], retours)


# ====================================================================== 3. chaque ligne porte
print("=== chaque ligne de la table porte ===")
REFUS, USINES, MEMES = [], [], []
for module in R.RENOMMAGES:
    for parents, cle, nom, chemin in lignes(module):
        # la première note qui porte cette clé (les assemblages : la première configuration qui a cette saisie)
        m = next((x for x, e in VIEILLES.items() if module_de(x) == module and any(cle in n for n in noeuds(e, parents))), None)
        if m is None:
            MEMES.append((module, chemin, "aucune note d'avant ne porte cette clé"))
            continue
        table = sans(module, chemin)
        try:
            rep = req(module=module, etat=copy.deepcopy(VIEILLES[m]))
        finally:
            R.RENOMMAGES[module] = table
        if rep == REFERENCE[m]:
            MEMES.append((module, chemin, "même réponse sans la ligne"))
        elif rep.get("ok") is not True:
            REFUS.append((module, chemin, str(rep.get("erreur"))))
        else:
            d_usine = {json.dumps(n[nom]) for n in noeuds(USINE[module], parents) if nom in n}
            relues = {json.dumps(n.get(nom)) for n in noeuds(rep["etat"], parents)}
            posees = {json.dumps(n.get(nom)) for n in noeuds(AUJOURDHUI[m], parents)}
            USINES.append((module, chemin, bool(rep.get("message")), relues <= d_usine and not relues & posees))
chk(f"chacune des {N_LIGNES} lignes porte : la ligne retirée, la note d'avant ne rend plus la réponse d'aujourd'hui", not MEMES and len(REFUS) + len(USINES) == N_LIGNES,
    MEMES)
chk(f"sans leur ligne, Maturité, Données béton et la poutre en bois REFUSENT la note d'avant ({len(REFUS)} lignes) — le refus nomme la clé « inconnue »",
    sorted({m for m, _, _ in REFUS}) == ["age", "bois", "donnees_beton"] and all("inconnu" in e for _, _, e in REFUS), REFUS)
chk(f"sans leur ligne, un assemblage et un garde-corps relisent la valeur d'USINE, sans refus ni message ({len(USINES)} lignes) : le défaut que la table évite",
    sorted({m for m, _, _, _ in USINES}) == ["assemblages", "garde_corps"] and all(not message and usine for _, _, message, usine in USINES),
    [u for u in USINES if u[2] or not u[3]])


def relu_sans_la_table(module, m, chemin, parents, nom):
    table = sans(module, chemin)
    try:
        rep = req(module=module, etat=copy.deepcopy(VIEILLES[m]))
    finally:
        R.RENOMMAGES[module] = table
    return [n.get(nom) for n in noeuds(rep.get("etat") or {}, parents)]


poutre_dc = relu_sans_la_table("assemblages", "assemblages/doubles_cornieres", "assemblages/*/values/nu_P", ["assemblages", "*", "values"], "nuance_P")
ancrage = relu_sans_la_table("garde_corps", "garde_corps", "cas/*/fixation/ancrage/classe", ["cas", "*", "fixation", "ancrage"], "classe_boulon")
chk("le sens du défaut évité : sans la table, la poutre porteuse S235 d'un assemblage d'avant est relue S355, et l'ancrage de classe 4.6 d'un garde-corps 8.8 "
    "— plus résistants que ce qui était saisi ; avec la table, S235 et 4.6",
    poutre_dc == ["S355"] and ancrage and set(ancrage) == {"8.8"}
    and [n["nuance_P"] for n in noeuds(req(module="assemblages", etat=copy.deepcopy(VIEILLES["assemblages/doubles_cornieres"]))["etat"], ["assemblages", "*", "values"])] == ["S235"]
    and {n["classe_boulon"] for n in noeuds(req(module="garde_corps", etat=copy.deepcopy(VIEILLES["garde_corps"]))["etat"], ["cas", "*", "fixation", "ancrage"])} == {"4.6"},
    (poutre_dc, ancrage))


# ====================================================================== 4. renommer
print("=== renommer ===")
deux = {"coulages": [{"classe": "C40/50", "beton": "C50/60"}, {"classe": "C25/30"}]}
chk("les deux noms à la fois : le nom d'aujourd'hui garde SA valeur, la clé d'avant part ; seule, elle donne la sienne",
    R.renommer("age", copy.deepcopy(deux)) == {"coulages": [{"beton": "C50/60"}, {"beton": "C25/30"}]})
abimes = [None, [], "note", 3, {}, {"coulages": None}, {"coulages": "x"}, {"coulages": {"classe": "C40/50"}}, {"coulages": [None, 3, "x", []]}]
rendus = []
for e in abimes:
    try:
        rendus.append(R.renommer("age", copy.deepcopy(e)) == e)
    except Exception as exc:  # noqa: BLE001 — le contrôle : aucune exception ne sort de ``renommer``
        rendus.append(repr(exc))
chk(f"un état abîmé ({len(abimes)} formes : rien, un texte, une liste à la place d'un dictionnaire…) est rendu tel quel, sans exception : "
    "c'est ``normaliser`` qui le dit", rendus == [True] * len(abimes), rendus)
ailleurs = {"classe": "hors chemin", "coulages": [None, {"durcissement": {"classe": "x"}, "classe": "C40/50"}], "poutres": [{"classe": "C24"}]}
chk("seul le chemin de la table est touché : la même clé ailleurs dans la note (plus haut, plus bas, sous un autre parent) garde son nom, et les "
    "éléments abîmés d'une liste sont laissés",
    R.renommer("age", copy.deepcopy(ailleurs)) == {"classe": "hors chemin", "coulages": [None, {"durcissement": {"classe": "x"}, "beton": "C40/50"}],
                                                   "poutres": [{"classe": "C24"}]})
chk("un module hors de la table (ou inconnu) : l'état rendu tel quel ; renommer deux fois ne change rien de plus",
    R.renommer("dalle", copy.deepcopy(deux)) == deux and R.renommer(None, copy.deepcopy(deux)) == deux and R.renommer("", copy.deepcopy(deux)) == deux
    and all(R.renommer(module_de(m), R.renommer(module_de(m), copy.deepcopy(e))) == R.renommer(module_de(m), copy.deepcopy(e)) for m, e in VIEILLES.items()))
chk(f"renommer rend la note d'aujourd'hui, à l'ordre des clés près : les {len(VIEILLES)} notes d'avant du point 2",
    all(R.renommer(module_de(m), copy.deepcopy(e)) == AUJOURDHUI[m] for m, e in VIEILLES.items()),
    [m for m, e in VIEILLES.items() if R.renommer(module_de(m), copy.deepcopy(e)) != AUJOURDHUI[m]])


# ====================================================================== 5. les trois lectures d'un état reçu
print("=== les trois lectures d'un état reçu ===")
vus = []
vrai = R.renommer


def espion(module, etat):
    vus.append((module, json.dumps(etat, sort_keys=True)))
    return vrai(module, etat)


R.renommer = espion
try:
    calcul = req(module="bois", etat=copy.deepcopy(VIEILLES["bois"]))
    fichier = req(module="bois", action="telecharger", quoi="fichier inconnu", etat=copy.deepcopy(VIEILLES["bois"]))
    envoi = req(module="poutre", action="transmettre", vers="module inconnu", etat=registre.module("poutre").nouvel_etat())
    neuve = req(module="bois", action="nouveau", etat=copy.deepcopy(VIEILLES["bois"]))
finally:
    R.renommer = vrai
vieille = json.dumps(VIEILLES["bois"], sort_keys=True)
chk("le calcul, le fichier à télécharger et l'envoi relisent l'état REÇU par la table, avant leur ``normaliser`` (une note neuve ne relit rien)",
    [m for m, _ in vus] == ["bois", "bois", "poutre"] and [e for m, e in vus if m == "bois"] == [vieille, vieille], [m for m, _ in vus])
chk("la note d'avant passe ces lectures : le calcul la rend, le fichier demandé n'est refusé que pour son nom (« Fichier inconnu »), jamais « ne se relit pas »",
    calcul == REFERENCE["bois"] and fichier.get("ok") is False and "Fichier inconnu" in str(fichier.get("erreur"))
    and not any("ne se relit pas" in str(r.get("erreur")) for r in (fichier, envoi)) and neuve.get("ok") is True and neuve["etat"] == USINE["bois"],
    (fichier, envoi))

# ====================================================================== 6. un libellé ne se tire pas du nom d'une clé
# (29/12/2026 — TROUVÉ par les photos figées, tests/test_reference_refonte.py : l'écran des assemblages tirait l'indice de γ du
#  NOM de la clé, par position — « g_M0 »[2:] ; la clé renommée « gamma_M0 », il écrivait « γ mma_M0 » dans 58 photos sur 59. Il
#  retire désormais le préfixe par son nom. Ici, le relevé direct : chaque γ que l'écran écrit, sur les configurations d'usine.)
print("=== un libellé ne se tire pas du nom d'une clé ===")
INDICES = {"M0", "M1", "M2", "M2,net", "M3", "M3,ser", "Mc", "Ms,N", "c"}
ecrits = {c: re.findall(r"γ<sub>(.*?)</sub>", json.dumps(req(module="assemblages", etat=dict(USINE["assemblages"], assemblages=[A.nouvel_assemblage(c)])),
                                                       ensure_ascii=False)) for c in TYPES}
chk(f"l'écran des assemblages écrit chaque γ avec un indice de la norme ({len(INDICES)} indices admis, les {len(TYPES)} configurations d'usine) — jamais un "
    "morceau du nom de la clé", all(len(v) >= 30 and set(v) <= INDICES for v in ecrits.values()),
    {c: (len(v), sorted(set(v) - INDICES)) for c, v in ecrits.items()})

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
