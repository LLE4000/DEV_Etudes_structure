# -*- coding: utf-8 -*-
"""Le module « Rigidité du sol » du SITE (api_web/sol.py) : ce que l'écran affiche est ce que le moteur (sol/rigidite.py)
calcule ; les saisies, les refus, les effets de bord de l'écran Streamlit ; l'import d'un essai ; l'échappement ; les
formules substituées ; les dessins (SVG bien formés, sans NaN) ; l'essai sans frottement (§ 11) et l'essai à frottement
(§ 12), découpés et vérifiés pour la fondation ; l'assise saisie en cote (§ 13).

    python3 tests/test_api_web_sol.py
"""
import copy
import json
import math
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
from urllib.parse import unquote

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

import compositions_dessin as CD  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import routeur as RT  # noqa: E402
from api_web import sol as M  # noqa: E402
from sol import rigidite as R  # noqa: E402

OK, KO = [], []
PIEGE = '<img src=x onerror=alert(1)>'


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def req(**k):
    return json.loads(RT.traiter(json.dumps(k)))


def neuf():
    return req(module="sol", action="nouveau")


def mod(etat, chemin, valeur):
    return req(module="sol", action="modifier", etat=copy.deepcopy(etat), chemin=[str(c) for c in chemin], valeur=valeur)


def texte(h):
    """Le texte d'un fragment HTML, sans balises ni entités (pour y chercher des nombres)."""
    t = re.sub(r"<[^>]+>", " ", h)
    return re.sub(r"\s+", " ", t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&#x27;", "'")
                  .replace("&quot;", '"').replace(C.NBSP, " ")).strip()


# (25/12/2026, charte E27) ce qui EXPLIQUE le résultat : replié sous une ligne, au pied (commun.hypotheses)
REPLI = re.compile(r'<details class="et-volet hyps" data-volet="hypotheses"><summary><span class="t">([^<]*)</span><span class="r">(\d+)</span>'
                   r'<svg\b.*?</svg></summary><div class="et-volet-c">(.*?)</div></details>', re.S)
AIDE = re.compile(r'<div class="hint">(.*?)</div>', re.S)


def fondation(sondages=None, **kw):
    f = R.nouvelle_fondation("T")
    if sondages is not None:
        f["sondages"] = []
        for i, couches in enumerate(sondages, start=1):
            s = R.nouveau_sondage(i, f"S{i}", premiere_couche=False)
            s["couches"] = [R.nouvelle_couche(h=h, type_sol=t, M=m, gamma=g) for h, t, m, g in couches]
            f["sondages"].append(s)
    f.update(kw)
    f = R.normaliser(f)
    f["trace"] = 0
    return {"version": 1, "fondations": [f], "actif": 0}


def moteur_de(f):
    """La fondation du MOTEUR dans celle du site : sans ce que le site y ajoute (api_web/sol.PROPRES — le sondage dessiné,
    les deux rapports M / qc d'un essai sans frottement, la couche dépliée)."""
    return {k: v for k, v in f.items() if k not in M.PROPRES}


def svgs_bien_formes(rep):
    """Chaque vue : un SVG (ou un bloc HTML de tableaux) qui se relit en XML, sans NaN ni infini dans ses nombres."""
    fautes = []
    for v in rep["vues"]:
        h = v["svg"]
        if h.startswith("<svg"):
            try:
                ET.fromstring(h)
            except ET.ParseError as e:
                fautes.append((v["cle"], str(e)))
        if re.search(r'="[^"]*\b(nan|inf)\b', h, re.I):
            fautes.append((v["cle"], "NaN ou infini"))
    return fautes


# ================================================================== 1. la note neuve = le moteur
print("=== 1. La note neuve : ce que l'écran affiche = ce que le moteur calcule")
r0 = neuf()
e0 = r0["etat"]
f0 = e0["fondations"][0]
res = R.resultats_profil(moteur_de(f0))
t0 = texte(r0["resultat"])
x = res["scia"][0]
chk("la note neuve est la note neuve de l'écran Streamlit (moteur : nouvelle_fondation) et dessine son premier sondage",
    moteur_de(f0) == R.nouvelle_fondation("F1") and f0["trace"] == 0)
chk("… le site y ajoute les deux rapports M / qc d'un essai sans frottement (1,5 et 2,25) et aucune couche dépliée",
    f0["qc_seul"] == {"a_bas": 1.5, "a_haut": 2.25} and f0["ouverte"] is None and set(f0) - set(R.nouvelle_fondation("F1")) == set(M.PROPRES))
chk(f"le k du sondage (centre) est celui du moteur : {C.fr(x['k_bas'], 2)} MN/m³ ; son tassement {C.fr(x['w_bas'], 1)} mm",
    f"{C.fr(x['k_bas'], 2)} MN/m³" in t0 and f"w = {C.fr(x['w_bas'], 1)} mm" in t0, t0[:300])
chk("le zonage de la dalle (centre, milieu du grand et du petit côté, angle) est celui du moteur, en MN/m³ et en kN/m³",
    all(texte(f"{C.fr(z['k_bas'], 2)} MN/m³") in t0 and texte(f"{C.fr(z['k_bas'] * 1000, 0)} kN/m³") in t0 for z in res["zonage"]), res["zonage"])
chk("le résumé de la note est une consultation (pas de taux) qui nomme la fondation et son k",
    r0["resume"]["taux"] is None and r0["resume"]["niveau"] == "i" and f"{C.fr(x['k_bas'], 2)} MN/m³" in r0["resume"]["gouvernant"], r0["resume"])
chk("les vues de la note neuve : diffusion, coupe, k(B), tableau SCIA — SVG bien formés", [v["cle"] for v in r0["vues"]] ==
    ["diffusion", "coupe", "kb", "scia"] and not svgs_bien_formes(r0), svgs_bien_formes(r0))
d = R.donnees_diffusion(res["resultats"][0], res["parametres"]["D"], res["parametres"]["nappe"])
dif = r0["vues"][0]["svg"]
chk(f"le graphique de diffusion porte la profondeur d'influence du moteur ({C.fr(d['z_influence'], 2)} m) et le critère 20 %",
    f"profondeur d'influence {C.fr(d['z_influence'], 2)} m" in texte(dif) and "20 % · σ' v0" in texte(dif)   # v0 en indice (tspan)
    and "σ'<tspan" in dif and "_v0" not in dif)
kb = R.k_fonction_B(res["resultats"][0]["bas"], res["resultats"][0]["haut"], 2.0, 2.0, 150.0, 1.0, None, 0.2)
# (lot DH, étape 5, la suite SUIT, ici et aux contrôles des dessins : un dessin porte ses compositions, tests/compositions_dessin.py)
chk("le graphique k(B) trace les 18 largeurs du moteur (k_fonction_B) : 18 points sur la borne basse, dans chaque composition",
    all(s_.count('r="2.6"') == 18 for s_ in CD.compositions(r0["vues"][2]["svg"]).values()) and len(kb["B"]) == 18)

# ================================================================== 2. les modes 3 à 6
print("\n=== 2. Les modes 3 à 6")
for m, attendu in (("rapide", lambda f: R.calcul_rapide(**f["rapide"])["k_MNm3"]), ("theories", lambda f: R.theories(**f["theories"])["k_retenu"]),
                   ("plat", lambda f: R.plat(**f["plat"])["keq"] / 1000.0)):
    r = mod(e0, ["mode"], m)
    f = r["etat"]["fondations"][0]
    k = attendu(f)
    nd = 0 if m == "plat" else 2
    chk(f"mode {m} : le verdict porte le k du moteur ({C.fr(k, nd)} MN/m³), une fenêtre de calcul, des vues bien formées",
        texte(C.fr(k, nd)) in texte(r["resultat"]) and r["volets"].count('class="flyout calcul"') == 1 and not svgs_bien_formes(r) and r["vues"],
        texte(r["resultat"])[:200])
r = mod(e0, ["mode"], "abaque")
ab = R.abaque(**r["etat"]["fondations"][0]["abaque"])
chk(f"mode abaque : les {len(ab['lignes'])} sols du moteur, chacun avec son k corrigé, dans le résultat et dans le tableau",
    all(C.esc(x_["type"]) in r["resultat"] and f"{C.fr(x_['k_bas'], 1)}–{C.fr(x_['k_haut'], 1)}" in r["resultat"] for x_ in ab["lignes"])
    and r["vues"][1]["svg"].count("<tr>") == len(ab["lignes"]) + 1)
th = mod(e0, ["mode"], "theories")
tt = R.theories(**th["etat"]["fondations"][0]["theories"])
chk("mode théories : les cinq méthodes du moteur, la retenue en avant, l'ancienne formule E/(2B) marquée « biaisée »",
    all(f"{C.fr(m_['k'], 2)} MN/m³" in texte(th["resultat"]) for m_ in tt["methodes"]) and "biaisée" in th["resultat"])
# (lot DH, étape 4, Traitement, 23/12/2026) la fenêtre de calcul de CHAQUE mode : au téléphone, la charte cache la colonne de
# texte (« Formule », « Nature »…) — son titre comme ses cases ; avant, le titre restait et chaque valeur se lisait sous le
# titre de sa voisine (« 15,71 » MN/m³ sous « k [kN/m³] », k pour B sous « k plaque »)
from outils_gardes import regle_tableau as RTAB  # noqa: E402
_tabs = {}
for m in (None, "profil", "rapide", "theories", "abaque", "plat"):
    _rep = req(action="nouveau") if m is None else mod(e0, ["mode"], m)
    for _h in (x for x in (_rep.get("resultat"), _rep.get("volets")) if isinstance(x, str)):
        for _t in RTAB.tableaux(_h):
            _tabs[tuple(x for _f, x in _t[0])] = (m, _t)
        chk(f"mode {m or 'cpt'} : au téléphone, chaque case d'un tableau de calcul se lit sous le titre de SA colonne",
            not RTAB.decalees(_h), RTAB.decalees(_h)[:2])
chk(f"… et les six tableaux de calcul du module sont lus ({len(_tabs)})", len(_tabs) >= 6, list(_tabs))
_ab = next(((t, li) for t, (_m, (t2, li)) in _tabs.items() if "Type de sol" in t), None)
chk("abaque au téléphone : « k plaque », « k pour B », « q pour w réf » au-dessus de LEURS valeurs, la nature cachée avec son titre",
    bool(_ab) and [x for f, x in _tabs[_ab[0]][1][0] if not f][1:] == ["k plaque", "k pour B = 2,0 m", "q pour w réf [kPa]"]
    and all(sum(1 for f, _x in li if not f) == 4 for li in _ab[1]), _ab and _ab[1][:2])
r = mod(mod(e0, ["mode"], "rapide")["etat"], ["rapide", "q"], "0")
chk("mode k = q / w : q = 0 donne k nul, statut « Calcul impossible »", r["resume"]["niveau"] == "x" and "Calcul impossible" in r["resultat"])

# ================================================================== 3. les saisies, les refus
print("\n=== 3. Les saisies et les refus")
REFUS = [(["B"], "0,1", "Largeur B"), (["L"], "0", "Longueur L"), (["D"], "-1", "Assise D"), (["q"], "0,5", "Pression q"), (["nu"], "0,5", "Poisson"),
         (["nappe"], "-2", "Nappe"), (["sondages", 0, "couches", 0, "gamma"], "30", "γ"), (["sondages", 0, "couches", 0, "h"], "-1", "Épaisseur"),
         (["sondages", 0, "couches", 0, "M"], "-5", "Module M"), (["critere"], "12", "critère"), (["B"], "abc", "illisible"),
         (["sondages", 0, "couches", 0, "type"], "Argile verte", "inconnu"), (["mode"], "7", "inconnue"), (["position"], "milieu", "position")]
fautes = []
for chemin, v, mot in REFUS:
    r = mod(e0, chemin, v)
    if not (r["ok"] and r["message"] and mot.lower() in r["message"].lower() and r["etat"] == e0):
        fautes.append((chemin, v, r.get("message"), r.get("erreur")))
chk(f"{len(REFUS)} saisies hors des bornes de l'écran (que Streamlit ramène EN SILENCE à la borne) ou illisibles sont REFUSÉES avec un "
    "message qui nomme le champ ; la note reste intacte", not fautes, fautes)
r = mod(e0, ["B"], "0,1")
chk(f"le message dit la valeur et la borne : « {r['message']} »", "0,1" in r["message"] and "0,2" in r["message"])
chk("les champs portent les bornes de l'écran pour un refus immédiat dans le navigateur (data-min, data-max)",
    'data-chemin="B" data-sorte="nombre" inputmode="decimal" value="2" data-min="0.2"' in r0["donnees"]
    and 'data-chemin="nu" data-sorte="nombre" inputmode="decimal" value="0,3" data-min="0.0" data-max="0.49"' in r0["donnees"])
r = mod(e0, ["L"], "1")
chk("L < B : B et L échangés pour le calcul, comme l'écran, et dit", "échangés" in r["resultat"] and r["etat"]["fondations"][0]["L"] == 1.0)
r = mod(e0, ["nappe_active"], True)
chk("cocher la nappe fait apparaître son champ (nappe à 3 m, la valeur initiale de l'écran)",
    'data-chemin="nappe"' in r["donnees"] and 'data-chemin="nappe"' not in r0["donnees"] and "Nappe à 3 m" in r["volets"])
# le préremplissage au changement de type
fautes = []
rng = random.Random(7)
for _ in range(40):
    j = rng.randrange(3)
    t = rng.choice(R.TYPES)
    e = copy.deepcopy(e0)
    if rng.random() < 0.5:
        e = mod(e, ["sondages", 0, "couches", j, "qc"], "0")["etat"]
        e = mod(e, ["sondages", 0, "couches", j, "M"], "0")["etat"]
    c = copy.deepcopy(e["fondations"][0]["sondages"][0]["couches"][j])
    R.appliquer_type(c, t)
    r = mod(e, ["sondages", 0, "couches", j, "type"], t)
    if r["etat"]["fondations"][0]["sondages"][0]["couches"][j] != R.normaliser_couche(c):
        fautes.append((t, c, r["etat"]["fondations"][0]["sondages"][0]["couches"][j]))
chk("changer le type d'une couche (40 tirages) : qc, Rf, M préremplis si qc et M sont nuls, γ du type toujours — le moteur (appliquer_type)",
    not fautes, fautes[:2])
# boutons : sondages et couches
r = mod(e0, ["sondages", "+"], 1)
s = r["etat"]["fondations"][0]["sondages"]
chk("« Ajouter un sondage » : CPT02 et le profil de départ profond de l'écran ; la liste et le menu « Dessiné » apparaissent",
    len(s) == 2 and s[1]["nom"] == "CPT02" and len(s[1]["couches"]) == 3 and 'data-chemin="trace"' in r["donnees"])
r2 = mod(r["etat"], ["sondages", 0, "copie"], 1)
s2 = r2["etat"]["fondations"][0]["sondages"]
chk("« Copier ce sondage » : « CPT01 (copie) », mêmes couches, identifiant neuf", len(s2) == 3 and s2[2]["nom"] == "CPT01 (copie)"
    and s2[2]["couches"] == s2[0]["couches"] and s2[2]["id"] == 3)
r3 = mod(mod(r2["etat"], ["trace"], "2")["etat"], ["sondages", 0, "-"], 1)
f3 = r3["etat"]["fondations"][0]
chk("supprimer un sondage avant le sondage dessiné : le dessin suit le même sondage", f3["trace"] == 1 and f3["sondages"][1]["nom"] == "CPT01 (copie)")
chk("le dernier sondage ne se supprime pas (message)", mod(e0, ["sondages", 0, "-"], 1)["message"] == "Il faut au moins un sondage")
r = mod(e0, ["sondages", 0, "couches", "+"], 1)
chk("« Ajouter une couche » : h = 1 m, type « — », M nul, EN BAS du profil — « ignorée (h ou M manquant) »",
    r["etat"]["fondations"][0]["sondages"][0]["couches"][-1] == R.nouvelle_couche() and "ignorée (h ou M manquant)" in r["donnees"])
e1 = fondation([[(5.0, "Sable dense", 60.0, 20.0)]])
chk("la dernière couche ne se supprime pas (message)", mod(e1, ["sondages", 0, "couches", 0, "-"], 1)["message"] == "Il faut au moins une couche")

# ================================================================== 4. l'import d'un essai
print("\n=== 4. L'import d'un essai (fichier, tableau collé), « Remplir le tableau »")
r = mod(e0, ["sondages", 0, "fichier"], {"nom": "CPT-DEMO.gef", "texte": M.ESSAI_DEMO})
s = r["etat"]["fondations"][0]["sondages"][0]
imp = R.lire_essai("CPT-DEMO.gef", M.ESSAI_DEMO, 3.0)
chk("un fichier GEF lu par le moteur (lire_essai) : l'essai en attente, sa nappe (2,40 m du fichier), finesse 0,25, épaisseur 0,50 m",
    s["import"] == imp and imp["nappe"] == 2.4 and imp["seuil"] == 0.25 and imp["h_min"] == 0.5)
ap = R.apercu_import(imp, 0.3)
chk(f"l'aperçu : {len(ap['lignes'])} couches découpées listées, les vues « Import » et « Découpage » en tête, les boutons et les exports",
    all(C.esc(x_["type"]) in r["donnees"] for x_ in ap["lignes"]) and [v["cle"] for v in r["vues"]][:2] == ["import", "import_tab"]
    and "Remplir le tableau" in r["donnees"] and "Abandonner" in r["donnees"] and "CSV des mesures" in r["donnees"] and "CSV des couches" in r["donnees"])
lien = re.search(r'download="CPT-DEMO_mesures.csv" href="data:text/csv;charset=utf-8,([^"]+)"', r["donnees"])
chk("l'export « CSV des mesures » est le CSV du moteur (csv_mesures), encodé dans le lien",
    lien is not None and unquote(lien.group(1)) == R.csv_mesures("CPT-DEMO", imp["points"]))
r4 = mod(r["etat"], ["sondages", 0, "import", "seuil"], "0.1")
chk("la finesse du découpage se règle (0,10) et le découpage suit", r4["etat"]["fondations"][0]["sondages"][0]["import"]["seuil"] == 0.1)
chk("une finesse hors de l'écran (0,7) est refusée", bool(mod(r["etat"], ["sondages", 0, "import", "seuil"], "0.7")["message"]))
rv = mod(r["etat"], ["sondages", 0, "import", "valider"], 1)
g = copy.deepcopy(r["etat"]["fondations"][0])
g = moteur_de(g)
R.valider_import(g, 0)
fv = rv["etat"]["fondations"][0]
gn = R.normaliser(g)
chk("« Remplir le tableau » : les REPORTS sont ceux du moteur (valider_import) — mesures gardées, nappe du sondage ET de la fondation "
    "cochée, nom et source pris dans le fichier ; les COUCHES, elles, sont celles du découpage vérifié pour la fondation (§ 12)",
    {k: v for k, v in moteur_de(fv).items() if k != "sondages"} == {k: v for k, v in gn.items() if k != "sondages"}
    and all(fv["sondages"][0][k] == gn["sondages"][0][k] for k in ("id", "nom", "source", "nappe", "points", "import", "colle"))
    and fv["nappe_active"] and fv["nappe"] == 2.4 and fv["sondages"][0]["nom"] == "CPT-DEMO" and fv["sondages"][0]["import"] is None
    and len(fv["sondages"][0]["couches"]) == len(gn["sondages"][0]["couches"]) + 1)
chk("après l'import, la vue « CPT » (qc, fs, Ic) apparaît et l'export des mesures brutes est offert",
    "cpt" in [v["cle"] for v in rv["vues"]] and "Exporter les mesures brutes (CSV)" in rv["donnees"] and not svgs_bien_formes(rv))
ra = mod(r["etat"], ["sondages", 0, "import", "annuler"], 1)
chk("« Abandonner » rend le sondage tel qu'il était", ra["etat"] == e0)
rf = mod(e0, ["sondages", 0, "fichier"], {"nom": "faux.gef", "texte": "pas un essai"})
chk(f"un fichier illisible est refusé avec le message de l'analyseur (« {rf['message'][:70]}… ») ; la note reste intacte",
    rf["message"].startswith("Lecture impossible") and rf["etat"] == e0)
rc = mod(e0, ["sondages", 0, "colle"], "0,5\t2,1\t30\n1,0\t2,4\t35\n1,5\t3,0\t40\n2,0\t5,2\t41\n2,5\t6,0\t44\n3,0\t8,0\t50\n")
sc = rc["etat"]["fondations"][0]["sondages"][0]
chk("un tableau collé (copié d'Excel) devient un essai en attente, lu par l'analyseur CSV de l'écran", sc["import"] is not None
    and sc["import"]["origine"] == "colle" and sc["import"]["points"][0] == [0.5, 2.1, 30.0])
rx = mod(e0, ["sondages", 0, "colle"], "rien de lisible")
chk("un tableau collé illisible : le texte est GARDÉ (pas perdu) et l'erreur dite sous la zone", rx["etat"]["fondations"][0]["sondages"][0]["colle"]
    == "rien de lisible" and "Tableau collé illisible" in rx["donnees"] and not rx["message"])
chk("réécrire le même tableau collé ne relance pas le découpage (les réglages de l'aperçu restent)",
    mod(mod(rc["etat"], ["sondages", 0, "import", "seuil"], "0.4")["etat"], ["sondages", 0, "colle"], sc["colle"])["etat"]["fondations"][0]
    ["sondages"][0]["import"]["seuil"] == 0.4)
# l'aperçu qui plante dans l'écran (dernières mesures sans frottement) : refusé avec un message, pas d'exception
pts = "\n".join(f"{z / 10:.2f};{2 + z % 3};{'' if z > 55 else 30 + z}" for z in range(1, 61))
rp = mod(e0, ["sondages", 0, "colle"], "Profondeur (m);qc (MPa);fs (kPa)\n" + pts)
chk("un essai dont les dernières mesures n'ont pas de frottement (l'écran Streamlit PLANTE au découpage) : un message, pas d'exception",
    rp["ok"] and ("découpage automatique échoue" in rp["donnees"] or "Aucune couche" in rp["donnees"] or "Remplir" in rp["donnees"]))

# (lot DH, étape 5) les messages de sol/ dits dans les mots du site : sans l'ancien écran, sans nom de fonction.
# (27/12/2026, la suite SUIT : Streamlit retiré, sol/ écrit lui-même ces mots — l'écran ne les redit plus, il n'ôte que la valeur
#  Python d'une lecture ratée ; le texte AFFICHÉ est celui d'avant, tenu ci-dessous sur ses trois phrases entières)
from sol import imports as SI  # noqa: E402
bruts = [R.decoupage_impossible(0.2), SI.PDF_REFUSE, R.EXPORT_COUCHES_IMPOSSIBLE]
dits = [M._dit(t) for t in bruts] + [M._dit("sondage illisible dans le fichier : {'id': None}"), M._dit("Largeur B : au moins 0,2 (saisi : −20,5)")]
chk("les messages de sol/ sont dits sans l'ancien écran ni nom de fonction, le sens gardé (découpage impossible, PDF, export, sondage illisible) ; "
    "un refus déjà juste ne change pas",
    not any(re.search(r"Streamlit|PyMuPDF|sol_\w+\.|[{\[]", t) for t in dits) and dits[0].endswith("Réduire l'épaisseur minimale, ou retirer ces dernières lignes du fichier.")
    and "0,2 m, n'ont pas d'indice Ic" in dits[0] and dits[3] == "sondage illisible dans le fichier" and dits[4] == "Largeur B : au moins 0,2 (saisi : −20,5)", dits)
chk("… et sol/ les écrit lui-même ainsi : les trois phrases affichées le jour du retrait de Streamlit, au mot près",
    dits[:3] == bruts and bruts == [
        "Le découpage automatique échoue sur ce sondage : ses dernières mesures, sur moins de 0,2 m, n'ont pas d'indice Ic (frottement nul ou absent, "
        "ou qc inférieur à la contrainte en place). Réduire l'épaisseur minimale, ou retirer ces dernières lignes du fichier.",
        "Un rapport PDF ne se lit pas ici : importer le fichier GEF ou CSV du bureau d'essais, ou recopier ses valeurs.",
        "Export des couches impossible : une couche au moins n'a pas de module (pas d'indice Ic, faute de frottement fs)."], bruts)

# ================================================================== 5. le fichier de l'écran Streamlit
print("\n=== 5. Reprendre le fichier « Enregistrer » de l'écran Streamlit")
payload = {"version": "v5.0", "soundings": [{"id": 1, "nom": "P1"}, {"id": 4, "nom": "P4"}], "orders": {"1": [1, 2], "4": [3]},
           "values": {"rs_mode": "2. Profil de sol saisi à la main", "rs_B": 3.0, "rs_L": 5.0, "rs_q": 220.0, "rs_nappe_active": True, "rs_nappe": 1.5,
                      "snd1_nom": "P1", "snd1_layer_1_h": 2.0, "snd1_layer_1_type": "Limon (loess)", "snd1_layer_1_M": 20.0,
                      "snd1_layer_2_h": 10.0, "snd1_layer_2_type": "Sable dense", "snd1_layer_2_M": 70.0, "snd4_nom": "P4",
                      "snd4_layer_3_h": 8.0, "snd4_layer_3_type": "Argile ferme / raide", "snd4_layer_3_M": 30.0}}
r = mod(e0, ["streamlit"], {"nom": "raideur_sol.json", "texte": json.dumps(payload)})
att = R.depuis_payload(payload, "F1")
chk("le fichier raideur_sol.json de l'écran remplace la fondation ouverte, relu par le moteur (depuis_payload), son nom gardé",
    moteur_de(r["etat"]["fondations"][0]) == att and r["etat"]["fondations"][0]["mode"] == "profil")
chk("un fichier qui n'est pas celui de l'écran est refusé avec un message ; la note reste intacte",
    mod(e0, ["streamlit"], {"nom": "x.json", "texte": "{\"a\": 1}"})["etat"] == e0
    and "Fichier refusé" in mod(e0, ["streamlit"], {"nom": "x.json", "texte": "pas du json"})["message"])

# ================================================================== 6. les cas de l'écran : avertissements, statuts
print("\n=== 6. Les avertissements de l'écran et le statut de la note")
cas = {
    "écarté": (fondation([[(10.0, "—", 0.0, 19.0)], [(2.0, "Limon (loess)", 15.0, 18.0), (18.0, "Sable dense", 70.0, 20.0)]]), "c", "n'entre pas dans les résultats"),
    "tous écartés": (fondation([[(10.0, "—", 0.0, 19.0)]]), "c", "Renseigner au moins une couche"),
    "incalculable": (fondation([[(2.0, "Limon (loess)", 20.0, 18.0), (2.0, "Personnalisé", 0.0, 19.0), (16.0, "Sable dense", 80.0, 20.0)]]), "c",
                     "k non calculable"),
    "profil court": (fondation([[(3.0, "Argile ferme / raide", 30.0, 19.0)]], B=4.0, L=4.0, D=0.0), "c", "Profil trop court — k surestimé"),
    "pression nette nulle": (fondation(D=4.0, q=40.0), "x", "pression nette nulle"),
    "plafond 6·B": (fondation([[(200.0, "Sable dense", 90.0, 8.0)]], B=2.0, L=2.0, D=0.0, q=5000.0, critere=10), "i", "Précision du site"),
    "encadré (M haut)": (None, "i", "vérifiée aux DEUX bornes"),
}
e_enc = copy.deepcopy(rv["etat"])
cas["encadré (M haut)"] = (e_enc, "i", "vérifiée aux DEUX bornes")
for nom, (e, niv, phrase) in cas.items():
    r = req(module="sol", action="calculer", etat=e)
    chk(f"{nom} : statut « {C.STATUTS[niv][1]} », message « {phrase} », dessins bien formés",
        r["ok"] and r["resume"]["niveau"] == niv and phrase in texte(r["resultat"]) and not svgs_bien_formes(r),
        (r.get("erreur"), r.get("resume"), texte(r.get("resultat", ""))[:300]))
r = req(module="sol", action="calculer", etat=cas["écarté"][0])
chk("plusieurs sondages : la vue « Sondages » (côte à côte, même échelle) et une fenêtre de calcul par sondage calculé, plus le zonage",
    "sondages" in [v["cle"] for v in r["vues"]] and re.findall(r'id="ck-(\w+)"', r["volets"]) == ["s0", "s1"]
    and "zonage de la dalle" in texte(r["volets"]).split("sondage", 1)[1], re.findall(r'id="ck-(\w+)"', r["volets"]))

# ================================================================== 7. les formules substituées
print("\n=== 7. Les formules de la fenêtre de calcul : les valeurs substituées redonnent le résultat du moteur")
rng = random.Random(20261107)
fautes, n = [], 0
for k in range(60):
    couches = [(round(rng.uniform(0.3, 6), 2), rng.choice(["Limon (loess)", "Sable dense", "Argile ferme / raide"]), round(rng.uniform(5, 90), 1),
                round(rng.uniform(15, 22), 1)) for _ in range(rng.randint(1, 4))] + [(30.0, "Sable dense", 60.0, 20.0)]
    e = fondation([couches], B=round(rng.uniform(0.5, 8), 2), L=round(rng.uniform(0.5, 12), 2), D=round(rng.uniform(0, 4), 2), q=round(rng.uniform(60, 400), 1),
                  q_net=rng.random() < 0.8, nappe_active=rng.random() < 0.5, nappe=round(rng.uniform(0, 6), 2))
    f = e["fondations"][0]
    resk = R.resultats_profil(moteur_de(f))
    if not resk["resultats"]:
        continue
    rr = resk["resultats"][0]
    termes, s_aff = M._sigma_d(rr["bas"], resk["parametres"]["D"])
    det = rr["detail"]
    n += 1
    if not math.isclose(s_aff, det["sigma_v0_assise"], rel_tol=1e-12, abs_tol=1e-9):
        fautes.append(("σv0(D)", s_aff, det["sigma_v0_assise"]))
    vol = req(module="sol", action="calculer", etat=e)["volets"]
    # (lot DH, étape 5 : « 132 kPa », « 104,4 kPa » — les mêmes écritures que le dessin des contraintes)
    if f"{C.saisie(det['sigma_v0_assise'], 0, 2)} kPa" not in vol or f"{C.saisie(det['q_net_kPa'], 0, 2)} kPa" not in vol:
        fautes.append(("affichage", k))
    if det["w_m"] > 1e-12 and f"{C.fr(det['q_net_kPa'], 1)} / {C.fr(det['w_m'], 5)}" not in vol:
        fautes.append(("k = q_net / w", k))
    if det["w_m"] > 1e-12 and not math.isclose(det["q_net_kPa"] / det["w_m"], det["k_kNm3"], rel_tol=1e-12):
        fautes.append(("k moteur", k))
chk(f"{n} fondations tirées : σ_v0(D) = Σ γ·h écrit terme à terme redonne la valeur du moteur ; q_net, w et k = q_net / w affichés "
    "sont ceux du moteur", not fautes and n > 40, fautes[:3])
p6 = R.plat(200.0, 300.0, 0.5, 30.0, True, 20.0, 20.0)
r = mod(mod(mod(e0, ["mode"], "plat")["etat"], ["plat", "L"], "300")["etat"], ["plat", "mortier"], True)
chk("mode plat : h_c = α·min(B ; L) = 0,5 × min(200 ; 300) = 100 mm, k_c, k_g et k_eq du moteur dans la fenêtre",
    "0,5 × min(200 ; 300)" in r["volets"] and f"{C.fr(p6['keq'] / 1000.0, 0)} MN/m³" in r["volets"] and f"{C.fr(p6['kg'] / 1000.0, 0)} MN/m³" in r["volets"])

# ================================================================== 8. les éléments, l'échappement, la note abîmée
print("\n=== 8. Plusieurs fondations, l'échappement, la note abîmée")
r = req(module="sol", action="ajouter", etat=e0)
r = mod(r["etat"], ["mode"], "plat")
chk("deux fondations dans la note, chacune sa méthode et son k dans la liste de la ligne de l'élément", r["donnees"].count('data-activer="') == 2
    and '<span class="dim">· Sondage CPT · k ' in r["donnees"] and '<span class="dim">· Plat en béton · k ' in r["donnees"] and r["elements"] == "")
r = req(module="sol", action="dupliquer", etat=r["etat"])
chk("copier la fondation ouverte : « F2 (copie) »", r["etat"]["fondations"][-1]["nom"] == "F2 (copie)" and r["etat"]["actif"] == 2)
r = req(module="sol", action="calculer", etat={"version": 1, "fondations": [e0["fondations"][0], cas["tous écartés"][0]["fondations"][0]], "actif": 0})
chk("le résumé de la note signale la fondation à compléter, même si elle n'est pas ouverte", r["resume"]["niveau"] == "c" and "T ·" in r["resume"]["gouvernant"])
fuites = []
for chemin in (["nom"], ["sondages", 0, "nom"]):
    rr = mod(e0, chemin, PIEGE)
    rr = mod(rr["etat"], ["sondages", 0, "fichier"], {"nom": PIEGE + ".gef", "texte": M.ESSAI_DEMO})
    for k_, h in (("resultat", rr["resultat"]), ("volets", rr["volets"]), ("donnees", rr["donnees"]), ("elements", rr["elements"]),
                  ("vues", "".join(v["svg"] for v in rr["vues"])), ("phrase", rr["phrase"])):
        if "<img" in h:
            fuites.append((chemin, k_))
chk("un nom piégé (fondation, sondage, fichier d'essai) est échappé partout, liens d'export compris", not fuites, fuites)
for abime, mot in (({"version": 1, "fondations": [{"B": -1}]}, "Largeur B"), ({"version": 1, "fondations": "x"}, "illisible"),
                   ({"version": 1, "fondations": [{"sondages": [{"id": 1, "couches": [{"type": "Argile verte"}]}]}]}, "type de sol")):
    rr = req(module="sol", action="calculer", etat=abime)
    chk(f"une note abîmée ({mot}) rend une erreur lisible, pas une exception", rr["ok"] is False and mot.lower() in rr["erreur"].lower(), rr.get("erreur"))
chk("pas de sélecteur dans ce module : aucune ligne n'en annonce, la brique répond vide",
    "data-pk" not in r0["resultat"] and "pk-vide" in req(module="sol", action="selecteur", etat=e0, role="x")["html"])

# ================================================================== 9. la relecture indépendante (07/11/2026)
print("\n=== 9. Relecture : vraisemblance, fichier Streamlit abîmé, légendes de l'écran, indices, disposition")
from api_web import dessin_sol as DS  # noqa: E402

for chemin, v in ((["B"], "1e308"), (["q"], "99999999"), (["sondages", 0, "couches", 0, "M"], "2e6")):
    rr = mod(e0, chemin, v)
    chk(f"{'/'.join(map(str, chemin))} = {v} : refusé (hors de toute vraisemblance), la note reste intacte",
        rr["ok"] and "vraisemblance" in (rr["message"] or "") and rr["etat"] == e0, rr.get("message") or rr.get("erreur"))
e_r = mod(e0, ["mode"], "rapide")["etat"]
rr = mod(e_r, ["rapide", "q"], "1e308")
chk("k = q / w : q = 1e308 refusé avec un message (l'écran Streamlit affichait « inf », le site levait une OverflowError)",
    rr["ok"] and "vraisemblance" in (rr["message"] or ""), rr.get("message") or rr.get("erreur"))
# (lot DH, étape 5, reliquat 57) les bornes se disent AVANT le moteur, dans l'écriture du site : pour CHAQUE clé bornée du moteur, le
# refus de l'écran est le sien, au signe « − » et à la virgule près — une borne ajoutée au moteur et oubliée ici rougit
from sol import qc_seul as QS  # noqa: E402


def _refus_de(fonction, *a):
    try:
        fonction(*a)
    except ValueError as e:
        return str(e)
    return ""


def _fondation_avec(cle, v):
    """La fondation dont la valeur ``cle`` du moteur (« B », « couche.h », « import.seuil », « plat.E ») vaut ``v``."""
    f = copy.deepcopy(e0["fondations"][0])
    bloc, _, k = cle.rpartition(".")
    if bloc == "couche":
        f["sondages"][0]["couches"][0][k] = v
    elif bloc == "import":
        f["sondages"][0]["import"] = {"nom": "x", "points": [[1.0, 1.0, 10.0]], k: v}
    elif bloc:
        f[bloc] = dict(f.get(bloc) or {}, **{k: v})
    else:
        f[k] = v
    return f


ecarts, dits = [], 0
for cle, (lo, hi) in R.BORNES.items():
    essais = ([lo - 0.125, lo - 20.5] if lo is not None else []) + ([hi + 0.125, hi + 20.5] if hi is not None else [])
    for v in essais:
        m, e = _refus_de(R.lire_nombre, v, cle), _refus_de(M._refuser_hors_bornes, _fondation_avec(cle, v))
        dits += 1
        if not m or e != m.replace("saisi : -", "saisi : −"):
            ecarts.append((cle, v, m, e))
    for v in (2.0e6, -2.0e6):
        m, e = _refus_de(R.lire_nombre, v, cle), _refus_de(M._refuser_hors_bornes, _fondation_avec(cle, v))
        if m.split("(saisi")[0] != e.split("(saisi")[0].replace("\u202f", " ") or "saisi : " + ("−" if v < 0 else "") + "2\u202f000\u202f000)" not in e:
            ecarts.append((cle, v, m, e))
for (k, nom), v in ((p, v) for p in M.RAPPORTS_QC for v in (0.125, 20.5)):
    m, e = _refus_de(QS.lire_a, v, nom), _refus_de(M._refuser_hors_bornes, {"qc_seul": {k: v}})
    dits += 1
    if not m or m != e:
        ecarts.append((k, v, m, e))
chk(f"les refus de bornes ({dits} valeurs, {len(R.BORNES)} champs) : l'écran les dit avant le moteur, mot pour mot, au signe « − »",
    dits > 50 and not ecarts, ecarts[:3])
rr = mod(e0, ["B"], "-20,5")
chk("« −20,5 » tapé dans la largeur : le refus répète « saisi : −20,5 » (avant : « saisi : -20,5 »)",
    rr["ok"] and "(saisi : −20,5)" in (rr["message"] or "") and rr["etat"] == e0, rr.get("message") or rr.get("erreur"))
rr = req(module="sol", action="calculer", etat={"version": 1, "fondations": [{"q": 1e308, "B": 1e308, "L": 1e308}]})
chk("une note .stab aux nombres démesurés : erreur lisible (ValueError nommant le champ), plus de ZeroDivisionError",
    rr["ok"] is False and "Error" not in rr["erreur"] and "vraisemblance" in rr["erreur"], rr.get("erreur"))
rr = req(module="sol", action="calculer", etat={"version": 1, "fondations": [{"sondages": [{"couches": [{"h": 1}], "points": [[1, 1e300, 2]]}]}]})
chk("des mesures CPT démesurées dans une note : refusées (« mesure illisible »)", rr["ok"] is False and "mesure illisible" in rr["erreur"],
    rr.get("erreur"))
for payload, mot in (({"version": "v5.0", "soundings": [None], "values": {}}, "sondage illisible"),
                     ({"version": "v5.0", "soundings": [{"id": "x"}], "values": {}}, "sondage illisible"),
                     ({"version": "v5.0", "soundings": [{"id": 1}], "orders": {"1": "abc"}, "values": {}}, "ordre des couches"),
                     ({"version": "v5.0", "soundings": "abc", "values": {}}, "illisible")):
    rr = mod(e0, ["streamlit"], {"nom": "raideur_sol.json", "texte": json.dumps(payload)})
    chk(f"fichier Streamlit abîmé ({mot}) : refusé en français, la fondation reste intacte",
        rr["ok"] and (rr["message"] or "").startswith("Fichier refusé") and mot in rr["message"] and "NoneType" not in rr["message"]
        and rr["etat"] == e0, rr.get("message"))
ok_ent = R.depuis_payload({"version": "v5.0", "soundings": [{"id": 1.0, "nom": "A"}], "orders": {"1": [1]}, "values": {"snd1_layer_1_h": 4.0}})
chk("un identifiant de sondage écrit 1.0 (entier en flottant) reste accepté, comme int() de l'écran", ok_ent["sondages"][0]["id"] == 1
    and ok_ent["sondages"][0]["couches"][0]["h"] == 4.0)
vues0 = {v["cle"]: v["svg"] for v in r0["vues"]}
# (lot DH, étape 5, la suite SUIT : les phrases écrites SOUS les graphiques répétaient la légende de leur vue — ôtées)
legendes0 = {v["cle"]: v["legende"] for v in r0["vues"]}
chk("chaque graphique dit ce qu'il montre une fois, dans la légende de sa vue : diffusion (« le calcul s'arrête où… ») et k(B) (« à sol identique… ») ; "
    "plus de phrase dessous",
    "le calcul s'arrête où Δσ croise le critère" in legendes0["diffusion"] and "à sol identique, k varie" in legendes0["kb"]
    and "À gauche le profil" not in texte(vues0["diffusion"]) and "À sol identique" not in texte(vues0["kb"]), legendes0)
fautes = []
for m in ("cpt", "rapide", "theories", "abaque", "plat"):
    e_m = mod(e0, ["mode"], m)["etat"]
    if m == "plat":
        e_m = mod(e_m, ["plat", "mortier"], True)["etat"]
    for v in mod(e_m, ["nom"], "F1")["vues"]:
        txt = " ".join(re.findall(r">([^<>]+)<", v["svg"]))
        for brut in ("q_net", "h_c", "E_c", "E_g", "t_g", "σ'v0", "_v0"):
            if brut in txt:
                fautes.append((m, v["cle"], brut))
chk("aucun indice écrit « à la développeur » dans les dessins (q_net, h_c, E_c, t_g, σ'v0 → indices en tspan)", not fautes, fautes)
chk("les nombres des dessins et des tableaux : espace fine insécable des milliers (un « 1 000 » ne se coupe pas)",
    DS.nombre(1234.5, 1) == "1 234,5" and DS.nombre(-12000, 0) == "−12 000" and DS.nombre(0.25) == "0,25")
sec = {m.group(1): m.group(2) for m in re.finditer(r'data-sec="(\w+)".*?<div class="rows">(.*?)(?=<div class="sec|$)', r0["donnees"], re.S)}
chk("la position de référence SCIA se choisit dans la première rubrique, « Fondation » (ouverte), pas dans les options repliées",
    'data-chemin="position"' in sec.get("fo", "") and 'data-chemin="position"' not in sec.get("op", "x"), list(sec))
chk("les libellés du menu Méthode sont courts (29 caractères au plus — le plus long qui tienne dans la colonne ; leur LARGEUR dans le menu "
    "est mesurée par le harnais, filtre « sol »)", max(len(t) for f_ in (f0, dict(f0, mode="profil")) for _, t in M._methodes(f_)) <= 29,
    [t for f_ in (f0, dict(f0, mode="profil")) for _, t in M._methodes(f_)])
court = fondation([[(4.0, "Argile ferme / raide", 30.0, 19.0)]], B=2.0, L=2.0, D=2.0)
rr = req(module="sol", action="calculer", etat=court)
h = rr["resultat"]
chk("profil trop court sous une assise profonde : la précision « D + 2,5·B = 7,0 m sous le TN » (le conseil de l'écran, 5 m, ne dit pas "
    "d'où il se compte) ; le message GRAVE est posé sous le verdict, avant les lignes",
    "D + 2,5·B = 7,0 m sous le TN" in texte(h) and h.find("Profil trop court") < h.find('class="els"') and rr["resume"]["niveau"] == "c",
    texte(h)[:300])
deux = fondation([[(2.0, "Limon (loess)", 22.0, 18.0), (30.0, "Sable dense", 70.0, 20.0)]] * 4, nappe_active=True, nappe=1.2, D=1.0)
for k_, s_ in enumerate(deux["fondations"][0]["sondages"]):
    s_["id"], s_["nom"] = k_ + 1, f"S{k_ + 1}"
rr = req(module="sol", action="calculer", etat=deux)
sv = next(v["svg"] for v in rr["vues"] if v["cle"] == "sondages")


def marge_des_reperes(svg):
    """(le bord droit de la dernière colonne, le bord gauche du premier repère de la marge) d'une composition large — un repère estimé à
    0,62 de sa taille par signe : plus large que l'encre."""
    bords = [float(a) + float(b) for a, b in re.findall(r'<rect x="([\d.]+)" y="[\d.]+" width="([\d.]+)" height="[\d.]+" fill="#[0-9a-f]+" stroke="#000"', svg)]
    reperes = [float(x_) - (0.62 * float(fs) * len(t_) if ancre == "end" else 0.0)
               for x_, ancre, fs, t_ in re.findall(r'<text x="([\d.]+)"[^>]*text-anchor="(\w+)" font-size="([\d.]+)"[^>]*>((?:assise|nappe)[^<]*)', svg)]
    return max(bords, default=1e9), min(reperes, default=-1e9)


marges = {n: marge_des_reperes(s_) for n, s_ in CD.compositions(sv).items() if n != "e"}
chk("vue « Sondages » : les colonnes restent à gauche de la marge des repères (assise, nappe ne les chevauchent plus), au PC et à la tablette",
    marges and all(a < b for a, b in marges.values()) and "assise 1 m" in texte(sv) and "nappe" in texte(sv), marges)

inc = fondation([[(2.0, "Limon (loess)", 20.0, 18.0), (2.0, "—", 0.0, 19.0), (16.0, "Sable dense", 80.0, 20.0)]])
rr = req(module="sol", action="calculer", etat=inc)
tout = rr["resultat"] + rr["volets"]
chk("le motif d'arrêt du moteur (« profil incomplet : 2.00 m … zone d'influence ») écrit à la française (2,00 m), sans double "
    "échappement (« &amp;#x27; »)", "2,00 m sans module" in tout and "2.00 m" not in tout and "&amp;" not in tout, texte(tout)[:200])

# ================================================================== 10. l'établi compact (la mise en forme des poutres, 12/11/2026)
print("\n=== 10. L'établi compact")
d0, h0 = r0["donnees"], r0["resultat"]
RUB = lambda h: re.findall(r'<div class="sec( open)?" data-sec="([^"]+)"( data-secondaire="1")?>', h)  # noqa: E731
SEC2 = ' data-secondaire="1"'
chk("la colonne de gauche est celle de l'établi compact : la ligne de la fondation ouverte, puis ses rubriques",
    'class="et-arbre et-arbre-c" data-fondationsol="0"' in d0 and d0.count('data-chemin="nom"') == 1, d0[:200])
chk("sondage CPT, UN sondage : « Fondation » et le sondage (ouverts : c'est là qu'on colle l'essai), sans rubrique « Sondages », puis trois "
    "rubriques secondaires (options de calcul, reprise de Streamlit, fiche mémo)",
    RUB(d0) == [(" open", "fo", ""), (" open", "s1", ""), ("", "op", SEC2), ("", "rs", SEC2), ("", "me", SEC2)], RUB(d0))
d2s = mod(e0, ["sondages", "+"], 1)["donnees"]
chk("… DEUX sondages : la rubrique « Sondages » (leur k, lequel est dessiné) revient, et les sondages sont repliés",
    RUB(d2s) == [(" open", "fo", ""), ("", "so", ""), ("", "s1", ""), ("", "s2", ""), ("", "op", SEC2), ("", "rs", SEC2), ("", "me", SEC2)]
    and 'data-chemin="trace"' in d2s and 'data-chemin="trace"' not in d0, RUB(d2s))
chk("… « Ajouter un sondage » reste atteignable avec un seul sondage : dans les actions de sa rubrique",
    d0.count('data-chemin="sondages/+"') == 1 and d2s.count('data-chemin="sondages/+"') == 3, (d0.count('data-chemin="sondages/+"'), d2s.count('data-chemin="sondages/+"')))
chk("la première rubrique porte la méthode ET la semelle : B, L, D, q, la nappe, la position de référence SCIA",
    all(f'data-chemin="{k}"' in sec.get("fo", "") for k in ("mode", "B", "L", "D", "q", "nappe_active", "position")), list(sec))
chk("les explications longues sont au survol de ⓘ, plus en paragraphes : la méthode, l'import d'un essai, les couches",
    '<div class="grp">Essai de sol<span class="aide" title="Les valeurs sont lues, jamais estimées' in d0
    and '<div class="grp">Couches, depuis le terrain naturel<span class="aide" title="Saisir tout le profil depuis la surface' in d0
    and 'title="Importer un essai (GEF, CSV, TXT, ou un tableau collé)' in d0 and "module OEDOMÉTRIQUE (déformation" not in texte(d0), "")
for m_, champs in (("rapide", ("rapide/q", "rapide/w")), ("theories", ("theories/E", "theories/B", "theories/L", "theories/nu")),
                   ("abaque", ("abaque/B", "abaque/w_ref")), ("plat", ("plat/B", "plat/L", "plat/alpha", "plat/E", "plat/mortier"))):
    rm = mod(e0, ["mode"], m_)
    fo = re.split(r'<div class="sec(?: open)?" data-sec=', rm["donnees"])[1]              # la première rubrique, entière
    chk(f"mode {m_} : ses champs sont dans la rubrique « Fondation », sous la méthode ; deux rubriques secondaires ; un bloc, une fenêtre",
        RUB(rm["donnees"]) == [(" open", "fo", ""), ("", "rs", SEC2), ("", "me", SEC2)] and 'data-chemin="mode"' in fo
        and all(f'data-chemin="{k}"' in fo for k in champs) and re.findall(r'id="ck-(\w+)"', rm["volets"]) == ["s0"]
        and rm["resultat"].count('<section class="et-bloc inc" data-theme="0">') == 1 and 'class="et-tout" data-calcul="s0"' in rm["resultat"]
        and all('class="et-ent"' in v.get("entete", "") for v in rm["vues"]), (RUB(rm["donnees"]), re.findall(r'id="ck-(\w+)"', rm["volets"])))
pos0 = R.ST.POSITIONS[f0["position"]]
chk("la tête du résultat : le nom de la fondation, puis la méthode, la semelle et sa charge ; plus de phrase sous le titre de la page",
    '<div class="et-rp"><b>F1</b><span>Sondage CPT · semelle 2 × 2 m à D = 1 m · q = 150 kPa</span></div>' in h0 and r0["phrase"] == "", h0[:300])
B0 = re.findall(r'<section class="et-bloc inc" data-theme="(\d)">.*?<span class="n">([^<]+)</span><span class="e">([^<]+)</span>', h0, re.S)
chk("deux blocs : « À encoder dans SCIA » (la position de référence) et « Zonage de la dalle » (quatre zones)",
    B0 == [("0", "À encoder dans SCIA", pos0), ("1", "Zonage de la dalle", "4 zones")], B0)
L0 = re.findall(r'<div class="el vc( gov)?" data-calcul="(\w+)"[^>]*><div class="l1"><b>([^<]+)</b><span class="et-mot c">([^<]+)</span></div>'
                r'<div class="l2"><span class="cmp">(.*?)</span></div></div>', h0)
chk("une ligne dit une VALEUR, jamais un taux : le sondage (son k, son tassement) puis les quatre zones (k en MN/m³, puis en kN/m³) ; "
    "chacune ouvre son calcul ; la zone de référence est marquée",
    len(L0) == 5 and "pct" not in "".join(re.findall(r'<div class="el vc.*?</div></div></div>', h0, re.S))
    and L0[0][1] == "s0" and L0[0][3] == texte(f"{C.fr(x['k_bas'], 2)} MN/m³") and L0[0][4] == f"w = {C.fr(x['w_bas'], 1)} mm"
    and [li[1] for li in L0[1:]] == ["s1"] * 4 and [li[2] for li in L0[1:]] == [z["libelle"] for z in res["zonage"]]
    and all(li[3].endswith("MN/m³") and li[4].endswith("kN/m³") for li in L0[1:])
    and [bool(li[0]) for li in L0[1:]] == [z["position"] == f0["position"] for z in res["zonage"]], L0)
# (25/12/2026, charte E27 — le contrôle SUIT : le rappel était DANS le bloc du zonage, quatre lignes d'explication sous ses quatre
#  zones ; le bloc ne porte plus que ses zones, le rappel est replié au pied avec les autres explications, et reste dit dans la
#  fenêtre de calcul du zonage, que le bloc ouvre)
chk("le rappel « le centre tasse plus que les bords » : une fois dans le résultat, replié au pied sous « Hypothèses et limites » — plus dans "
    "le bloc du zonage, qui ne porte que ses zones — et dans la fenêtre du zonage",
    h0.count("Le centre tasse plus que les bords") == 1 and "Le centre tasse plus que les bords" not in h0.split('data-theme="1"')[1].split("</section>")[0]
    and REPLI.search(h0) is not None and "Le centre tasse plus que les bords" in REPLI.search(h0).group(3)
    and "Le centre tasse plus que les bords" in r0["volets"], "")
chk("deux fenêtres de calcul : celle du sondage (s0, le bouton « tout le calcul » du premier bloc) et celle du zonage (s1)",
    re.findall(r'id="ck-(\w+)"', r0["volets"]) == ["s0", "s1"] and 'class="et-tout" data-calcul="s0"' in h0 and 'class="et-tout" data-calcul="s1"' in h0)
ENT = [texte(v["entete"]) for v in r0["vues"]]
chk("chaque vue porte son en-tête technique : le titre et ce qu'elle dessine, la méthode et la semelle, k à la position de référence ; "
    "pas de bande d'efforts (k n'est pas un effort)",
    all('class="et-ent"' in v["entete"] and "et-eff" not in v["entete"] for v in r0["vues"])
    and all("Sondage CPT · semelle 2 × 2 m à D = 1 m · q = 150 kPa" in t_ and f"k = {texte(C.fr(x['k_bas'], 2))} MN/m³ ({pos0.lower()})" in t_ for t_ in ENT)
    and ENT[0].startswith("Diffusion ·") and ENT[3].startswith("À encoder dans SCIA · " + pos0), ENT)
chk("plus de cadre « Dans cette note » ; une fondation seule : pas de statut de note", r0["elements"] == "" and r0["statut_html"] == "")
deux_f = req(module="sol", action="ajouter", etat=e0)
chk("deux fondations : la note dit son statut", deux_f["statut_html"] != "" and deux_f["etat"]["actif"] == 1, deux_f["statut_html"])
cp = req(module="sol", action="dupliquer", etat=deux_f["etat"], index=0)
chk("copier F1 (par son rang) : la copie s'insère juste après elle, et s'ouvre", [g["nom"] for g in cp["etat"]["fondations"]] == ["F1", "F1 (copie)", "F2"]
    and cp["etat"]["actif"] == 1, [g["nom"] for g in cp["etat"]["fondations"]])
rt = mod(e0, ["mode"], "theories")
LT = re.findall(r'<div class="el vc( gov)?" data-calcul="s0"[^>]*><div class="l1"><b>([^<]+)</b><span class="et-mot (\w)">', rt["resultat"])
chk("théories : la méthode retenue est marquée, la formule biaisée de la version 4 est en orange ; chaque ligne dit son domaine",
    len(LT) == 5 and [bool(g) for g, _, _ in LT] == [True, False, False, False, False] and [n for _, _, n in LT] == ["c", "c", "c", "c", "v"]
    # (audit du 28/11/2026, SOL-E01 — le harnais suit : le domaine finit déjà par « — biaisée », « · biaisée » le redisait)
    and "· retenue</span>" in rt["resultat"] and "— biaisée</span>" in rt["resultat"] and "biaisée · biaisée" not in rt["resultat"], LT)
ri = req(module="sol", action="calculer", etat=inc)
chk("un sondage au k non calculable : sa ligne le dit en rouge, sans valeur", '<span class="et-mot r">—</span>' in ri["resultat"]
    and "k non calculable" in ri["resultat"], texte(ri["resultat"])[:300])
ra = req(module="sol", action="calculer", etat=mod(e0, ["sondages", "0", "fichier"], {"nom": "CPT-DEMO.gef", "texte": M.ESSAI_DEMO})["etat"])
chk("un essai en attente : la rubrique de son sondage s'ouvre d'elle-même (c'est ce qu'on est en train de faire)",
    (" open", "s1", "") in RUB(ra["donnees"]) and ra["vues"][0]["cle"] == "import" and 'class="et-ent"' in ra["vues"][0]["entete"], RUB(ra["donnees"]))

# ================================================================== 11. premier cas réel (02/12/2026) : essai sans frottement, tri de l'écran
print("\n=== 11. Essai sans frottement (qc seul), découpage vérifié, module prudent, tri de l'écran (03/12/2026)")
from sol import qc_seul as Q  # noqa: E402

# un essai synthétique au pas de 20 cm : préforage jusqu'à 1,21 m (mesure de tête à 0,01), 2,2 MPa, une couche MOLLE à 0,6 MPa
# de 3,8 à 7,2 m, puis 9 MPa — les sondages réels du premier cas ne sont pas dans le dépôt
QCS = [(round(1.21 + 0.2 * i, 2), 0.01 if i == 0 else (2.2 if 1.21 + 0.2 * i <= 3.8 else (0.6 if 1.21 + 0.2 * i <= 7.2 else 9.0))) for i in range(70)]
COLLE_QC = "\n".join(f"{z:.2f};{q:.2f}".replace(".", ",") for z, q in QCS)
e11 = mod(e0, ["D"], "2")["etat"]
rq = mod(e11, ["sondages", 0, "colle"], COLLE_QC)
fq = rq["etat"]["fondations"][0]
impq = fq["sondages"][0]["import"]
chk("un essai SANS frottement collé : en attente, aucune mesure ne porte fs ; l'épaisseur minimale de ses couches naturelles part à 0,40 m "
    "(0,50 m pour un essai à frottement)",
    rq["message"] is None and impq is not None and all(p[2] is None for p in impq["points"]) and impq["h_min"] == 0.4
    and mod(e11, ["sondages", 0, "fichier"], {"nom": "CPT-DEMO.gef", "texte": M.ESSAI_DEMO})["etat"]["fondations"][0]["sondages"][0]["import"]["h_min"] == 0.5,
    rq["message"])
dq = rq["donnees"]
apq = dq[dq.index('class="secard sol-attente"'):dq.index("Couches, depuis le terrain naturel")]
chk("son aperçu : il le dit, ne demande QUE la nappe et les deux rapports M / qc (1,5 et 2,25) — ni finesse Ic ni épaisseur minimale —, puis un "
    "tableau, une ligne par couche (profondeurs, qc, M bas – haut), la profondeur sans mesure dite telle, l'ASSISE marquée entre deux lignes ; "
    "le nombre de points n'est écrit qu'une fois",
    "Essai sans frottement" in texte(apq) and 'data-chemin="qc_seul/a_bas"' in apq and 'data-chemin="qc_seul/a_haut"' in apq
    and 'data-chemin="sondages/0/import/nappe"' in apq and "import/h_min" not in apq and "import/seuil" not in apq
    and "profondeur (m) q c (MPa) M (MPa)" in texte(apq) and apq.count('<tr class="sol-dq">') == 4 and apq.count('<tr class="sol-dq sans">') == 1
    and "pas de mesure (préforage)" in apq and "<td>1,31 – 2,00</td><td>2,20</td><td>3,3 – 4,95</td>" in apq
    and apq.count('class="sol-assise"') == 1 and "assise de la fondation · 2,00 m" in texte(apq)
    and apq.index("1,31 – 2,00") < apq.index('class="sol-assise"') < apq.index("2,00 – 3,71")
    and texte(apq).count("70 points") == 1 and "Tableau collé · 70 points de 1,21 à 15,01 m" in texte(apq), texte(apq)[:700])
chk("… et ce que ces couches gardent d'écart avec le calcul mesure par mesure, pour CETTE fondation (ici aucun : l'essai est en paliers)",
    "Ces couches résument les 70 mesures : pour cette fondation, k y est celui du calcul mesure par mesure." in texte(apq), texte(apq)[-500:])
ancien = moteur_de(copy.deepcopy(fq))
R.valider_import(ancien, 0)
rvq = mod(rq["etat"], ["sondages", 0, "import", "valider"], 1)
fv11 = rvq["etat"]["fondations"][0]
cq = fv11["sondages"][0]["couches"]
molles = [c for c in cq if 0 < c["qc"] < 1.0]
chk(f"« Remplir le tableau » — AVANT (R.valider_import, inchangé) : {len(ancien['sondages'][0]['couches'])} couche de "
    f"{ancien['sondages'][0]['couches'][0]['h']:g} m au qc moyen {ancien['sondages'][0]['couches'][0]['qc']:g} MPa, sans module ; "
    f"MAINTENANT : {len(cq)} couches, la molle retrouvée ({molles[0]['qc']:g} MPa), M = 1,5 · qc et M haut = 2,25 · qc",
    len(ancien["sondages"][0]["couches"]) == 1 and ancien["sondages"][0]["couches"][0]["M"] == 0.0 and ancien["sondages"][0]["couches"][0]["qc"] > 4.0
    and rvq["message"] is None and len(cq) >= 4 and len(molles) >= 1 and all(abs(c["qc"] - 0.6) < 0.01 for c in molles)
    and all(abs(c["M"] / c["qc"] - 1.5) < 0.01 and abs(c["M_haut"] / c["qc"] - 2.25) < 0.012 for c in cq if c["qc"] > 0), [(c["h"], c["qc"], c["M"], c["M_haut"]) for c in cq])
chk("… la tête sans mesure (0 à 1,31 m) est une couche SANS module ; les mesures sont gardées, la nappe reportée, l'essai n'attend plus ; "
    "une couche finit à l'assise (D = 2 m) : aucune ne la chevauche",
    cq[0]["h"] == 1.31 and cq[0]["M"] == 0.0 and cq[0]["qc"] == 0.0 and len(fv11["sondages"][0]["points"]) == len(QCS)
    and fv11["nappe_active"] and fv11["sondages"][0]["import"] is None and fv11["ouverte"] is None
    and any(abs(sum(c["h"] for c in cq[:j + 1]) - 2.0) < 1e-9 for j in range(len(cq))), [c["h"] for c in cq])
t11 = texte(rvq["resultat"])
r11 = R.resultats_profil(moteur_de(fv11))
chk(f"le résultat est celui du moteur sur ces couches (k = {C.fr(r11['scia'][0]['k_bas'], 2)} à {C.fr(r11['scia'][0]['k_haut'], 2)} MN/m³) et dit d'où il vient : "
    "le rapport M / qc retenu, et où se fait le tassement",
    f"{C.fr(r11['scia'][0]['k_bas'], 2)}–{C.fr(r11['scia'][0]['k_haut'], 2)} MN/m³" in t11
    and "Module tiré de la pointe : M = 1,5 × q c (bas) à 2,25 × q c (haut)" in t11 and "Où se fait le tassement" in t11
    and "% dans la couche de" in t11, t11[-700:])
chk("les rapports se règlent : 2 et 3 → l'aperçu suit ; un rapport hors de 0,3 à 10 est refusé avec un message",
    mod(rq["etat"], ["qc_seul", "a_bas"], "2")["etat"]["fondations"][0]["qc_seul"] == {"a_bas": 2.0, "a_haut": 2.25}
    and "<td>4,4 – 4,95</td>" in mod(rq["etat"], ["qc_seul", "a_bas"], "2")["donnees"]
    and "entre 0,3 et 10" in (mod(rq["etat"], ["qc_seul", "a_haut"], "12")["message"] or ""), mod(rq["etat"], ["qc_seul", "a_haut"], "12")["message"])

# le tableau du laboratoire collé tel quel (quatre colonnes, tabulations, deux lignes d'en-tête)
LABO = "D\tTAW  / DNG\tqc\tQt\nm\tm\tMPa\tKN\n" + "\n".join(f"{z:.2f}\t{52.40 - z:.2f}\t{q:.2f}\t{q * 2.7:.2f}".replace(".", ",") for z, q in QCS)
rl = mod(e11, ["sondages", 0, "colle"], LABO)
il = rl["etat"]["fondations"][0]["sondages"][0]["import"]
chk("le tableau du laboratoire (profondeur, COTE, qc, effort total) collé tel quel : la colonne des cotes est écartée, qc est qc — et la "
    "cote de la surface du sondage est dite (52,40)",
    il is not None and [round(p[1], 2) for p in il["points"][:3]] == [q for _, q in QCS[:3]] and all(p[2] is None for p in il["points"])
    and il["avertissements"] and "Surface du sondage à la cote 52,40" in il["avertissements"][0] and "Tableau du laboratoire reconnu" in texte(rl["donnees"]),
    il and il["points"][:3])
CSV_LABO = "D;TAW / DNG;qc;Qt\nm;m;MPa;KN\n" + "\n".join(f"{z:.2f};{52.40 - z:.2f};{q:.2f};{q * 2.7:.2f}" for z, q in QCS)
try:
    R.lire_essai("S03.csv", CSV_LABO, 3.0)
    refus_avant = ""
except ValueError as e:
    refus_avant = str(e)
rf_ = mod(e11, ["sondages", 0, "fichier"], {"nom": "S03.csv", "texte": CSV_LABO})
if_ = rf_["etat"]["fondations"][0]["sondages"][0]["import"]
chk("le même classeur enregistré en CSV — AVANT : refusé (« Colonnes non reconnues », l'en-tête « D ; TAW / DNG ; qc ; Qt » n'est pas lu) ; "
    "MAINTENANT : lu, nommé d'après le fichier", "Colonnes non reconnues" in refus_avant and rf_["message"] is None and if_ is not None
    and if_["nom"] == "S03" and "Tableau du laboratoire" in if_["source"] and if_["origine"] == "fichier" and if_["h_min"] == 0.4, (refus_avant, rf_["message"]))

# le découpage VÉRIFIÉ : une pointe qui croît avec la profondeur (3,5 % par mesure, de 1 à 15 MPa), sous une semelle de 2 m à 4 m
RAMPE = [(round(0.5 + 0.2 * i, 2), round(1.0 * 1.035 ** i, 3)) for i in range(80)]
COLLE_RAMPE = "\n".join(f"{z:.2f};{q:.3f}".replace(".", ",") for z, q in RAMPE)
PTS_RAMPE = [(z, q, None) for z, q in RAMPE]
FIN_RAMPE = [{"h": c["h"], "gamma": 19.0, "M": c["M_bas"], "nom": "x"} for c in Q.modules(Q.decouper(PTS_RAMPE, 0.0, 1.0))]


def semelle(B, L, D):
    e = e0
    for ch, v in ((["B"], B), (["L"], L), (["D"], D)):
        e = mod(e, ch, v)["etat"]
    return e


def k_mesures(f, pos="centre"):
    """k du MOTEUR sur le profil mesure par mesure de la rampe (une couche par mesure, M = 1,5 · qc), pour la fondation f."""
    p = R.parametres(moteur_de(f))
    return R.ST.tassement(FIN_RAMPE, p["B"], p["L"], p["q"], D=p["D"], nappe_m=p["nappe"], critere=p["crit"], position=pos, q_net=p["q_net"])["k_MNm3"]


rr1 = mod(semelle("2", "2", "4"), ["sondages", 0, "colle"], COLLE_RAMPE)
NATURELLES = Q.lignes_tableau(Q.modules(Q.decouper(PTS_RAMPE, coupes=(4.0,))))          # sans affinage : ce que l'essai montre, coupé à l'assise
n_nat = len(NATURELLES)
n_aff = len(re.findall(r'<tr class="sol-dq( sans)?">', rr1["donnees"]))
rv1 = mod(rr1["etat"], ["sondages", 0, "import", "valider"], 1)
f1 = rv1["etat"]["fondations"][0]
k_tab, k_fin = R.resultats_profil(moteur_de(f1))["scia"][0]["k_bas"], k_mesures(f1)
brut1 = copy.deepcopy(f1)
brut1["sondages"][0]["couches"] = [dict(R.nouvelle_couche(h=x["h"], qc=x["qc"], M=x["M"]), M_haut=x["M_haut"]) for x in NATURELLES]
k_brut = R.resultats_profil(moteur_de(M.normaliser({"version": 1, "fondations": [brut1], "actif": 0})["fondations"][0]))["scia"][0]["k_bas"]
chk(f"le découpage est VÉRIFIÉ pour la fondation : sous une semelle de 2 × 2 m à D = 4 m, les {n_nat} couches naturelles de la rampe (coupées à "
    f"l'assise) donneraient k = {k_brut:.2f} MN/m³ pour {k_fin:.2f} mesure par mesure ({100 * (k_brut / k_fin - 1):+.0f} %) ; affiné ({n_aff} lignes), "
    f"le tableau rempli rend {k_tab:.2f} ({100 * (k_tab / k_fin - 1):+.1f} %)", n_aff > n_nat and abs(k_brut / k_fin - 1) > 0.10
    and abs(k_tab / k_fin - 1) <= Q.TOLERANCE + 0.005 and rv1["message"] is None, (n_nat, n_aff, k_brut, k_tab, k_fin))
chk("… l'aperçu dit l'écart qui reste (« k s'y écarte de … % du calcul mesure par mesure »), et le sondage rempli n'a pas d'avis",
    re.search(r"pour cette fondation, k s'y écarte de \d,\d % du calcul mesure par mesure", texte(rr1["donnees"])) is not None
    and "ne résument plus" not in rv1["donnees"] and abs(M._ecart_tableau(f1, f1["sondages"][0])) <= Q.TOLERANCE + 0.005,
    M._ecart_tableau(f1, f1["sondages"][0]))

# … puis la fondation CHANGE : le découpage fait pour une dalle ne tient plus sous une semelle
rd = mod(mod(semelle("6,3", "17,5", "2,25"), ["sondages", 0, "colle"], COLLE_RAMPE)["etat"], ["sondages", 0, "import", "valider"], 1)
fd = rd["etat"]["fondations"][0]
rs_ = mod(mod(rd["etat"], ["B"], "1")["etat"], ["L"], "1")
fs_ = rs_["etat"]["fondations"][0]
ec_ = M._ecart_tableau(fs_, fs_["sondages"][0])
k_s, k_sf = R.resultats_profil(moteur_de(fs_))["scia"][0]["k_bas"], k_mesures(fs_)
chk(f"le tableau rempli pour une dalle de 6,3 × 17,5 m (aucun avis : écart {100 * M._ecart_tableau(fd, fd['sondages'][0]):+.1f} %), puis la fondation "
    f"devient une semelle de 1 × 1 m : l'écran dit que ces couches ne résument plus l'essai (k {100 * ec_:+.0f} % ; le moteur : {100 * (k_s / k_sf - 1):+.0f} %) "
    "et propose « Redécouper l'essai »",
    "ne résument plus" not in rd["donnees"] and abs(ec_) > M.ECART_ALERTE and abs(ec_ - (k_s / k_sf - 1)) < 0.01
    and "Ces couches ne résument plus l'essai pour cette fondation : k y sort" in texte(rs_["donnees"])
    and ("trop grand" if ec_ > 0 else "trop petit") in texte(rs_["donnees"])
    and rs_["donnees"].count('data-chemin="sondages/0/redecouper"') == 2, (ec_, k_s, k_sf))
rr2 = mod(rs_["etat"], ["sondages", 0, "redecouper"], 1)
i2 = rr2["etat"]["fondations"][0]["sondages"][0]["import"]
chk("« Redécouper l'essai » rouvre l'aperçu sur les mesures GARDÉES du sondage (rien à recoller), pour la fondation du moment ; les couches ne "
    "bougent pas tant qu'on n'a pas validé, et « Abandonner » les laisse",
    rr2["message"] is None and i2 is not None and len(i2["points"]) == len(RAMPE) and i2["h_min"] == 0.4 and i2["nom"] == fs_["sondages"][0]["nom"]
    and rr2["etat"]["fondations"][0]["sondages"][0]["couches"] == fs_["sondages"][0]["couches"]
    and 'data-chemin="sondages/0/redecouper"' not in rr2["donnees"] and "Essai sans frottement" in texte(rr2["donnees"])
    and mod(rr2["etat"], ["sondages", 0, "import", "annuler"], 1)["etat"]["fondations"][0]["sondages"][0]["couches"] == fs_["sondages"][0]["couches"],
    rr2["message"])
rr3 = mod(rr2["etat"], ["sondages", 0, "import", "valider"], 1)
f3 = rr3["etat"]["fondations"][0]
chk(f"… « Remplir le tableau » redécoupe pour la semelle : {len(fs_['sondages'][0]['couches'])} → {len(f3['sondages'][0]['couches'])} couches, "
    f"l'écart retombe à {100 * M._ecart_tableau(f3, f3['sondages'][0]):+.1f} % et l'avis disparaît",
    rr3["message"] is None and abs(M._ecart_tableau(f3, f3["sondages"][0])) <= Q.TOLERANCE + 0.005 and "ne résument plus" not in rr3["donnees"]
    and len(f3["sondages"][0]["couches"]) > len(fs_["sondages"][0]["couches"]), M._ecart_tableau(f3, f3["sondages"][0]))
rg = mod(mod(e0, ["sondages", 0, "fichier"], {"nom": "CPT-DEMO.gef", "texte": M.ESSAI_DEMO})["etat"], ["sondages", 0, "import", "valider"], 1)
rg2 = mod(rg["etat"], ["sondages", 0, "redecouper"], 1)
chk("un sondage SANS essai gardé n'a pas ce bouton, et l'action y est refusée avec sa raison ; un essai à frottement validé l'a aussi : il "
    "rouvre SON aperçu (finesse Ic, épaisseur 0,50 m)",
    "redecouper" not in d0 and mod(e0, ["sondages", 0, "redecouper"], 1)["message"] == "Ce sondage n'a pas d'essai à redécouper"
    and rg["donnees"].count('data-chemin="sondages/0/redecouper"') == 1 and rg2["message"] is None
    and rg2["etat"]["fondations"][0]["sondages"][0]["import"]["h_min"] == 0.5 and 'data-chemin="sondages/0/import/seuil"' in rg2["donnees"],
    mod(e0, ["sondages", 0, "redecouper"], 1)["message"])

# les couches en lignes ; celle qu'on modifie se déplie ; l'assise marquée
chk("les couches d'un sondage sont des LIGNES (profondeurs, sol, qc, M) : aucune carte dépliée à l'ouverture, donc aucun champ de couche ; "
    "l'ASSISE (1 m) est marquée une fois, au-dessus de la première couche qui descend sous elle",
    d0.count('class="sol-rang"') == 3 and 'class="secard sol-couche' not in d0 and "couches/0/M" not in d0
    and "Limon (loess) · q c 2 · M 22 MPa" in texte(d0) and d0.count('class="sol-assise"') == 1
    and d0.index('class="sol-assise"') < d0.index('class="sol-rang"') and "assise de la fondation · 1,00 m" in texte(d0), texte(d0)[:400])
da = mod(e0, ["D"], "2")["donnees"]
chk("… assise à 2 m, au droit d'une limite de couche : la marque passe entre la première et la deuxième ligne",
    da.count('class="sol-assise"') == 1 and da.index('data-valeur="0/0"') < da.index('class="sol-assise"') < da.index('data-valeur="0/1"'), "")
ro = mod(e0, ["ouverte"], "0/1")
do = ro["donnees"]
chk("un clic sur une ligne la déplie SEULE : ses champs (épaisseur, pointe, module, module haut, poids, frottement), les autres restent des lignes",
    ro["etat"]["fondations"][0]["ouverte"] == [0, 1] and do.count('class="sol-rang"') == 2 and do.count('class="secard sol-couche on"') == 1
    and all(f'data-chemin="sondages/0/couches/1/{k}"' in do for k in ("type", "h", "qc", "M", "M_haut", "gamma", "rf")) and "couches/0/M" not in do, "")
chk("… la même une seconde fois la replie ; une couche qui n'existe pas est refusée ; une couche ajoutée s'ouvre (elle est à remplir)",
    mod(ro["etat"], ["ouverte"], "0/1")["etat"]["fondations"][0]["ouverte"] is None and mod(e0, ["ouverte"], "0/9")["message"] == "Couche inconnue"
    and mod(e0, ["sondages", 0, "couches", "+"], 1)["etat"]["fondations"][0]["ouverte"] == [0, 3], mod(e0, ["ouverte"], "0/9")["message"])
dqo = mod(rvq["etat"], ["ouverte"], "0/1")["donnees"]
chk("le frottement Rf ne se montre que s'il existe : absent d'une couche d'un essai sans frottement — qui dit son rapport (M = 1,5 × qc) sans "
    "proposer le geste « Prudent » : elle l'est déjà", 'couches/1/rf"' not in dqo and 'couches/1/M_haut"' in dqo and "sol-prudent" not in dqo
    and "M = 1,5 × q c" in texte(dqo))
svg_dif = next(v["svg"] for v in rvq["vues"] if v["cle"] == "diffusion")
chk("dans les dessins, une couche sans type porte sa POINTE (« qc 2,2 MPa », plus un tiret) et un module faible garde ses décimales "
    "(« M = 3,3 MPa », « M = 0,9 MPa » : « M = 3 » et « M = 1 » ne distinguaient rien)",
    "qc 2,2 MPa" in svg_dif and "M = 3,3 MPa" in svg_dif and "M = 0,9 MPa" in svg_dif and ">—<" not in svg_dif
    and "M = 22 MPa" in next(v["svg"] for v in r0["vues"] if v["cle"] == "diffusion"), re.findall(r">(qc [^<]+|M = [^<]+)<", svg_dif)[:8])
y_nappe = float(re.search(r'<rect x="66" y="([\d.]+)" width="58" height="15"', svg_dif).group(1)) + 16
y_noms = [float(y) for y in re.findall(r'<text x="137" y="([\d.]+)" text-anchor="middle" font-size="11(?:\.5)?"', svg_dif)]
chk("… et l'étiquette « nappe », posée sur sa ligne à gauche du profil, ne passe plus sur celle d'une couche : la nappe (3 m) tombe au milieu "
    "de la couche de 2,00 à 3,71 m, dont l'étiquette descend SOUS la ligne (vu sur le premier essai réel : « nappe » sur « qc 1,64 MPa »)",
    len(y_noms) >= 4 and not any(y_nappe - 16 < y + 3 and y - 11 < y_nappe + 1 for y in y_noms) and min(y for y in y_noms if y > y_nappe) - 11 > y_nappe,
    (y_nappe, y_noms))

# le module : le rapport M / qc en clair, la valeur prudente d'un geste, le module haut à la main
to = texte(do)
chk("sous la couche dépliée (sable, qc 8,5, M 37) : son rapport « M = 4,35 × q c », dit élevé (les rapports de sondage prennent 1,5 à 2,5), et le "
    "« M suggéré (qc) » de l'écran devenu « littérature, valeur haute : 57 MPa »",
    "M = 4,35 × q c : élevé (rapports de sondage : 1,5 à 2,5)" in to and "littérature, valeur haute : 57 MPa" in to and "M suggéré" not in to, to[:900])
rp = mod(ro["etat"], ["sondages", 0, "couches", 1, "prudent"], 1)
chk("le bouton « Prudent : M = 1,5 × q c = 12,75 MPa » pose 1,5 · qc sur la couche (le bouton s'efface : c'est fait) ; sans pointe, il le dit",
    "Prudent : M = 1,5 × q c = 12,75 MPa" in to and rp["message"] is None and rp["etat"]["fondations"][0]["sondages"][0]["couches"][1]["M"] == 12.75
    and "sol-prudent" not in rp["donnees"] and "M = 1,5 × q c" in texte(rp["donnees"])
    and "saisir d'abord la pointe" in (mod(mod(ro["etat"], ["sondages", 0, "couches", 1, "qc"], "0")["etat"], ["sondages", 0, "couches", 1, "prudent"], 1)["message"] or ""), rp["message"])
rh = mod(ro["etat"], ["sondages", 0, "couches", 1, "M_haut"], "60")
chk("le module HAUT se saisit à la main (60 MPa : k devient une fourchette) ; vidé, plus d'encadrement ; un texte est refusé",
    rh["etat"]["fondations"][0]["sondages"][0]["couches"][1]["M_haut"] == 60.0 and "vérifiée aux DEUX bornes" in texte(rh["resultat"])
    and mod(rh["etat"], ["sondages", 0, "couches", 1, "M_haut"], "")["etat"]["fondations"][0]["sondages"][0]["couches"][1]["M_haut"] is None
    and (mod(ro["etat"], ["sondages", 0, "couches", 1, "M_haut"], "abc")["message"] or "").startswith("Saisie refusée"), mod(ro["etat"], ["sondages", 0, "couches", 1, "M_haut"], "abc")["message"])
chk("une pointe sous 0,5 MPa est signalée : très mou, peut-être organique (les rapports prennent alors 0,5 à 0,7 × qc)",
    "très mou, peut-être organique" in texte(mod(ro["etat"], ["sondages", 0, "couches", 1, "qc"], "0,4")["donnees"]), "")

# la dalle plus légère que les terres enlevées
enn = cas["pression nette nulle"][0]
rn = req(module="sol", action="calculer", etat=enn)
chk("fondation plus légère que les terres enlevées (q = 40 kPa à D = 4 m) : « Calcul impossible », et la rubrique « Fondation » dit pourquoi, "
    "chiffres à l'appui, avec le geste « Calculer en pression brute »",
    "Calcul impossible" in texte(rn["resultat"]) and "Calculer en pression brute" in texte(rn["resultat"])
    and "La fondation pèse moins que les terres enlevées : q = 40 kPa pour" in texte(rn["donnees"])
    and '<button type="button" class="btn sm primary sol-brute" data-chemin="q_net" data-valeur="false">' in rn["donnees"], texte(rn["donnees"])[:500])
rb = mod(rn["etat"], ["q_net"], "false")
chk("… ce geste décoche la pression nette : k est calculé, et l'avis disparaît",
    rb["message"] is None and rb["etat"]["fondations"][0]["q_net"] is False and rb["resume"]["niveau"] == "i" and "sol-brute" not in rb["donnees"], rb["resume"])

# le menu, le message des deux bornes, les notes d'avant
opts = re.findall(r'<option value="([a-z]+)"( selected)?>([^<]+)</option>', d0.split('data-chemin="mode"')[1].split("</select>")[0])
chk("le menu « Méthode » est trié : le calcul sur le terrain d'abord, sous un seul libellé, puis quatre « Outil · … »",
    [(k, t) for k, _, t in opts] == [("cpt", "Sondage CPT ou couches"), ("rapide", "Outil · k = q / w"),
                                    ("theories", "Outil · comparer les théories"), ("abaque", "Outil · abaque des sols"), ("plat", "Outil · plat en béton")], opts)
dprof = mod(e0, ["mode"], "profil")
chk("… une note en mode « profil saisi » (un fichier Streamlit, une note d'avant) garde sa méthode, lisible dans le menu, et se calcule de même",
    dprof["message"] is None and ('<option value="profil" selected>Profil saisi à la main</option>' in dprof["donnees"])
    and texte(dprof["resultat"]).count("MN/m³") > 0, "")
chk("le message des deux bornes — AVANT : « un k élevé augmente les moments de pointe » (c'est l'inverse sous une charge : M = P / 4β croît "
    "quand k baisse) ; MAINTENANT : un k faible augmente les tassements ET les moments de flexion",
    "un k faible augmente les tassements et les moments de flexion sous les charges ; un k élevé concentre les pressions" in texte(rh["resultat"])
    and "moments de pointe" not in texte(rh["resultat"]) and "moments de pointe" not in M.MEMO and "moments de flexion de la dalle" in M.MEMO
    and M.DEUX_BORNES in M.page_resultats(rh["etat"])["messages"], "")
abimee = req(module="sol", action="calculer", etat={"version": 1, "fondations": [dict(f0, qc_seul={"a_bas": 99, "a_haut": 2})], "actif": 0})
chk("une note d'AVANT (sans les clés du site) se relit avec leurs défauts ; une clé abîmée est refusée avec sa raison",
    M.normaliser({"version": 1, "fondations": [moteur_de(f0)], "actif": 0})["fondations"][0]["qc_seul"] == {"a_bas": 1.5, "a_haut": 2.25}
    and M.normaliser({"version": 1, "fondations": [dict(f0, ouverte=[7, 7])], "actif": 0})["fondations"][0]["ouverte"] is None
    and "entre 0,3 et 10" in str(abimee), str(abimee)[:300])
for nom_, rep_ in (("essai collé", rq), ("tableau rempli", rvq), ("tableau du laboratoire", rl), ("couche dépliée", ro), ("pression nette nulle", rn),
                   ("rampe affinée", rr1), ("avis d'écart", rs_), ("essai rouvert", rr2)):
    chk(f"… les vues de l'état « {nom_} » sont des SVG bien formés, sans NaN", not svgs_bien_formes(rep_), svgs_bien_formes(rep_))

# ================================================================== 12. l'essai à frottement, vérifié pour la fondation
print("\n=== 12. Essai AVEC frottement : coupé à l'assise, affiné pour la fondation, nommé par sa classe de Robertson (03/12/2026)")
import contextlib  # noqa: E402

from sol import frottement as FR  # noqa: E402


@contextlib.contextmanager
def mute(module, nom, valeur):
    avant = getattr(module, nom)
    setattr(module, nom, valeur)
    try:
        yield
    finally:
        setattr(module, nom, avant)


def apercu_de(rep):
    """La carte de l'essai en attente (le premier), jusqu'à la liste des couches de SON sondage."""
    d_ = rep["donnees"]
    a_ = d_.index('class="secard sol-attente"')
    return d_[a_:d_.index("Couches, depuis le terrain naturel", a_)]


def k_mesures_fs(f, i=0, borne=2):
    """k du MOTEUR (centre) sur le profil MESURE PAR MESURE de l'essai gardé par le sondage : une couche par mesure, à son module
    de Robertson (sol/frottement.cellules_tableau, sans aucune limite de couche), au poids des couches du tableau."""
    s_ = f["sondages"][i]
    lus = [R.lire_couche(c) for c in s_["couches"]]
    cel = FR.cellules_tableau([tuple(p_) for p_ in s_["points"]], [sum(lv["h"] for lv in lus)], s_["nappe"], f["nu"])
    fins, z_ = [], 0.0
    for lv in lus:
        z_ += lv["h"]
        fins.append(z_)
    prof = [{"h": cel[0][0], "gamma": lus[0]["gamma"], "M": None, "nom": "x"}] if cel[0][0] > 1e-9 else []
    for c in cel:
        j = min(next((j for j, x_ in enumerate(fins) if (c[0] + c[1]) / 2 <= x_), len(lus) - 1), len(lus) - 1)
        prof.append({"h": c[1] - c[0], "gamma": lus[j]["gamma"], "M": c[borne], "nom": "x"})
    p_ = R.parametres(moteur_de(f))
    return R.ST.tassement(prof, p_["B"], p_["L"], p_["q"], D=p_["D"], nappe_m=p_["nappe"], critere=p_["crit"], position="centre", q_net=p_["q_net"])["k_MNm3"]


def k_tableau(f):
    return R.resultats_profil(moteur_de(f))["scia"][0]["k_bas"]


# une argile dont la pointe croît avec la profondeur (0,65 MPa à 0,2 m, 3,1 MPa à 10 m), sous une semelle de 1 × 1 m assise à 1 m
CROIT = M._essai_fs_demo("croit")
rc = mod(semelle("1", "1", "1"), ["sondages", 0, "colle"], CROIT)
fc = rc["etat"]["fondations"][0]
apc = apercu_de(rc)
n_lig = apc.count('<tr class="sol-dq">')
chk("un essai AVEC frottement collé : son aperçu le dit, garde la nappe et les deux réglages de l'écran (finesse Ic, épaisseur minimale) — pas "
    "les rapports M / qc —, puis un tableau : ses couches (profondeurs, qc, M bas – haut) rangées sous le nom de leur sol, l'ASSISE marquée "
    "entre deux lignes (le premier mètre, I c = 3,00, y est une argile ; le reste un limon argileux)",
    rc["message"] is None and "Essai avec frottement" in texte(apc) and all(f'data-chemin="sondages/0/import/{k}"' in apc for k in ("nappe", "seuil", "h_min"))
    and "qc_seul" not in apc and "profondeur (m) q c (MPa) M (MPa)" in texte(apc) and apc.count('<tr class="sol-dq-nat">') == 2
    and apc.index("Argile silteuse à argile") < apc.index("0,00 – 1,00") < apc.index("Limon argileux à argile limoneuse")
    and n_lig >= 4 and apc.count('class="sol-assise"') == 1
    and "assise de la fondation · 1,00 m" in texte(apc) and apc.index("0,00 – 1,00") < apc.index('class="sol-assise"') < apc.index("<td>1,00 – ")
    and "Tableau collé · 50 points de 0,20 à 10,00 m" in texte(apc), texte(apc)[:600])
chk("… et ce que ces couches gardent d'écart avec le calcul mesure par mesure, pour CETTE fondation",
    re.search(r"Ces couches résument les 50 mesures : pour cette fondation, k s'y écarte de \d,\d % du calcul mesure par mesure", texte(apc)) is not None,
    texte(apc)[-400:])
anc = moteur_de(copy.deepcopy(fc))
R.valider_import(anc, 0)
anc = M.normaliser({"version": 1, "fondations": [anc], "actif": 0})["fondations"][0]
rv12 = mod(rc["etat"], ["sondages", 0, "import", "valider"], 1)
f12 = rv12["etat"]["fondations"][0]
c12 = f12["sondages"][0]["couches"]
k_av, k_si, k_fin = k_tableau(anc), k_tableau(f12), k_mesures_fs(f12)
chk(f"« Remplir le tableau » — AVANT (R.valider_import, inchangé) : {len(anc['sondages'][0]['couches'])} couche de {anc['sondages'][0]['couches'][0]['h']:g} m, "
    f"k = {k_av:.2f} MN/m³ pour {k_fin:.2f} mesure par mesure ({100 * (k_av / k_fin - 1):+.0f} %, du côté non conservatif) ; MAINTENANT : "
    f"{len(c12)} couches, k = {k_si:.2f} ({100 * (k_si / k_fin - 1):+.1f} %)",
    len(anc["sondages"][0]["couches"]) == 1 and k_av / k_fin - 1 > 0.30 and rv12["message"] is None and len(c12) == n_lig
    and abs(k_si / k_fin - 1) <= Q.TOLERANCE + 0.005, (k_av, k_si, k_fin, len(c12)))
chk("… une couche finit à l'assise (aucune ne la chevauche) ; les modules sont écrits au millième (l'écran : au dixième), bas et haut ; "
    "chaque couche garde Ic et sa classe ; son TYPE reste à choisir (« — ») — l'écran écrivait « Argile ferme / raide » sur cette argile "
    "de 0,9 MPa",
    any(abs(sum(c["h"] for c in c12[:j + 1]) - 1.0) < 1e-9 for j in range(len(c12)))
    and any(abs(c["M"] - round(c["M"], 1)) > 1e-9 for c in c12) and all(c["M_haut"] > c["M"] > 0 for c in c12)
    and all(c["type"] == "—" and c["Ic"] is not None and c["sbt"] == R.ST.sbt_from_ic(c["Ic"])[1] for c in c12)
    and [c["sbt"] for c in c12][:2] == ["Argile silteuse à argile", "Limon argileux à argile limoneuse"]
    and anc["sondages"][0]["couches"][0]["type"] == "Argile ferme / raide" and c12[0]["qc"] < 1.0, [(c["h"], c["qc"], c["M"], c["M_haut"], c["type"]) for c in c12])
chk("… les mêmes reports que l'import de l'écran : mesures gardées, nappe sur le sondage et la fondation, l'essai n'attend plus ; aucun avis "
    "d'écart ; les lignes des couches portent le NOM du sol (sa classe de Robertson)",
    len(f12["sondages"][0]["points"]) == 50 and f12["nappe_active"] and f12["sondages"][0]["import"] is None and f12["ouverte"] is None
    and "ne résument plus" not in rv12["donnees"] and abs(M._ecart_tableau(f12, f12["sondages"][0])) <= Q.TOLERANCE + 0.005
    and rv12["donnees"].count('class="sol-rang"') == len(c12)
    and texte(rv12["donnees"]).count("Argile silteuse à argile · q c") == 1 and texte(rv12["donnees"]).count("Limon argileux à argile limoneuse · q c") == len(c12) - 1,
    M._ecart_tableau(f12, f12["sondages"][0]))
t12 = texte(rv12["resultat"])
r12 = R.resultats_profil(moteur_de(f12))["scia"][0]
rapports = [c["M"] / c["qc"] for c in c12]
chk(f"le résultat est celui du moteur sur ces couches (k = {C.fr(r12['k_bas'], 2)} à {C.fr(r12['k_haut'], 2)} MN/m³) et dit d'où vient le module : "
    f"Robertson, M = {C.nb(min(rapports), 1)} à {C.nb(max(rapports), 1)} × qc à sa borne basse, en face des 1,5 à 2,5 des rapports de sondage",
    f"{C.fr(r12['k_bas'], 2)}–{C.fr(r12['k_haut'], 2)} MN/m³" in t12 and "Où se fait le tassement" in t12
    and f"Module tiré de q c et f s (Robertson) : M = {C.nb(min(rapports), 1)} à {C.nb(max(rapports), 1)} × q c selon les couches, à sa borne basse. "
        "Les rapports de sondage belges prennent 1,5 à 2,5 × q c" in t12 and "Module tiré de la pointe" not in t12, t12[-800:])
chk("… une note aux couches saisies à la main (sans indice Ic) ne dit rien de Robertson", "Robertson" not in texte(r0["resultat"]))

# la fondation CHANGE : le découpage fait pour un radier ne tient plus sous une semelle
rd12 = mod(mod(semelle("6,3", "17,5", "2,25"), ["sondages", 0, "colle"], CROIT)["etat"], ["sondages", 0, "import", "valider"], 1)
fd12 = rd12["etat"]["fondations"][0]
rs12 = mod(mod(rd12["etat"], ["B"], "1")["etat"], ["L"], "1")
fs12 = rs12["etat"]["fondations"][0]
ec12 = M._ecart_tableau(fs12, fs12["sondages"][0])
chk(f"le tableau rempli pour un radier de 6,3 × 17,5 m (écart {100 * M._ecart_tableau(fd12, fd12['sondages'][0]):+.1f} %, k tient à "
    f"{100 * (k_tableau(fd12) / k_mesures_fs(fd12) - 1):+.1f} % du calcul mesure par mesure), puis la fondation devient une semelle de 1 × 1 m : l'écran "
    f"dit que ces couches ne résument plus l'essai (k {100 * ec12:+.0f} % ; le moteur : {100 * (k_tableau(fs12) / k_mesures_fs(fs12) - 1):+.0f} %) et propose "
    "« Redécouper l'essai »",
    "ne résument plus" not in rd12["donnees"] and abs(k_tableau(fd12) / k_mesures_fs(fd12) - 1) <= Q.TOLERANCE + 0.005 and abs(ec12) > M.ECART_ALERTE
    and abs(ec12 - (k_tableau(fs12) / k_mesures_fs(fs12) - 1)) < 0.02
    and "Ces couches ne résument plus l'essai pour cette fondation : k y sort" in texte(rs12["donnees"])
    and ("trop grand" if ec12 > 0 else "trop petit") in texte(rs12["donnees"]) and rs12["donnees"].count('data-chemin="sondages/0/redecouper"') == 2,
    (ec12, k_tableau(fs12), k_mesures_fs(fs12)))
rr12 = mod(mod(rs12["etat"], ["sondages", 0, "redecouper"], 1)["etat"], ["sondages", 0, "import", "valider"], 1)
fr12 = rr12["etat"]["fondations"][0]
chk(f"… « Redécouper l'essai » puis « Remplir le tableau » : {len(fs12['sondages'][0]['couches'])} → {len(fr12['sondages'][0]['couches'])} couches, "
    f"l'écart retombe à {100 * M._ecart_tableau(fr12, fr12['sondages'][0]):+.1f} % et l'avis disparaît",
    rr12["message"] is None and abs(M._ecart_tableau(fr12, fr12["sondages"][0])) <= Q.TOLERANCE + 0.005 and "ne résument plus" not in rr12["donnees"],
    M._ecart_tableau(fr12, fr12["sondages"][0]))
rm12 = mod(rv12["etat"], ["sondages", 0, "couches", 1, "M"], str(c12[1]["M"] * 2).replace(".", ","))
chk("un module RETOUCHÉ à la main (doublé) n'est pas un écart de découpage : l'avis ne juge que les LIMITES des couches",
    rm12["message"] is None and "ne résument plus" not in rm12["donnees"]
    and abs(M._ecart_tableau(rm12["etat"]["fondations"][0], rm12["etat"]["fondations"][0]["sondages"][0]) - M._ecart_tableau(f12, f12["sondages"][0])) < 1e-9)

# le préforage : la première mesure est à 1,20 m, la semelle assise à 0,80 m
PREFORE = M._essai_fs_demo("prefore")
rp12 = mod(semelle("1,5", "1,5", "0,8"), ["sondages", 0, "colle"], PREFORE)
app = apercu_de(rp12)
anc_p = moteur_de(copy.deepcopy(rp12["etat"]["fondations"][0]))
R.valider_import(anc_p, 0)
anc_p = M.normaliser({"version": 1, "fondations": [anc_p], "actif": 0})["fondations"][0]
rpv = mod(rp12["etat"], ["sondages", 0, "import", "valider"], 1)
fp12 = rpv["etat"]["fondations"][0]
chk("un essai PRÉFORÉ (première mesure à 1,20 m) : la profondeur au-dessus de sa tranche est dite « pas de mesure (préforage) », et l'aperçu "
    "prévient que l'assise (0,80 m) est au-dessus de la première mesure",
    app.count('<tr class="sol-dq sans">') == 1 and "0,00 – 1,00 pas de mesure (préforage)" in texte(app)
    and "L'assise (0,80 m) est au-dessus de la première mesure (1,00 m) : k ne sera calculé qu'avec un module saisi au tableau" in texte(app), texte(app)[:700])
chk(f"… versé au tableau — AVANT : la première couche de l'écran remonte à la surface, k = {k_tableau(anc_p):.1f} MN/m³ calculé sur du sol non mesuré ; "
    "MAINTENANT : une couche de 1 m SANS module, « k non calculable » tant qu'il n'est pas saisi",
    anc_p["sondages"][0]["couches"][0]["M"] > 0 and k_tableau(anc_p) > 0 and fp12["sondages"][0]["couches"][0] == dict(R.nouvelle_couche(h=1.0), gamma=19.0)
    and "k non calculable" in texte(rpv["resultat"]) and "profil incomplet" in texte(rpv["resultat"]), fp12["sondages"][0]["couches"][0])
rpm = mod(rpv["etat"], ["sondages", 0, "couches", 0, "M"], "8")
chk("… son module saisi (8 MPa), k est calculé", rpm["message"] is None and k_tableau(rpm["etat"]["fondations"][0]) > 0
    and "k non calculable" not in texte(rpm["resultat"]))
rpb = mod(semelle("1,5", "1,5", "1,6"), ["sondages", 0, "colle"], PREFORE)
chk("… assise à 1,60 m, sous le préforage : pas d'avis, et k se calcule dès le tableau rempli",
    "au-dessus de la première mesure" not in apercu_de(rpb)
    and k_tableau(mod(rpb["etat"], ["sondages", 0, "import", "valider"], 1)["etat"]["fondations"][0]) > 0)

# le sol organique : 1,4 m de tourbe (qc 0,25 MPa, Rf 9 %) sous 2 m de limon
TOURBE = M._essai_fs_demo("tourbe")
rt12 = mod(semelle("2", "2", "1"), ["sondages", 0, "colle"], TOURBE)
apt = apercu_de(rt12)
rtv = mod(rt12["etat"], ["sondages", 0, "import", "valider"], 1)
ct = rtv["etat"]["fondations"][0]["sondages"][0]["couches"]
jt = next(j for j, c in enumerate(ct) if c["Ic"] is not None and c["Ic"] >= 3.6)
rap_t = [x for c in ct if c["Ic"] is not None and c["Ic"] >= 3.6 for x in (c["M"] / c["qc"], c["M_haut"] / c["qc"])]
chk(f"la tourbe (I c ≥ 3,6) est signalée dans l'aperçu, chiffres à l'appui : la corrélation y donne M = {C.nb(min(rap_t), 1)} à {C.nb(max(rap_t), 1)} × qc, "
    "les rapports de sondage 0,5 à 0,7 — sa classe est écrite en couleur d'avis",
    apt.count('<tr class="sol-dq-nat org">') == 1 and "Sol organique, tourbe" in texte(apt)
    and f"Sol organique d'après Robertson (I c ≥ 3,6) de 2,00 à 3,40 m : la corrélation y donne M = {C.nb(min(rap_t), 1)} à {C.nb(max(rap_t), 1)} × q c , quand "
        "les rapports de sondage prennent 0,5 à 0,7 × q c pour l'argile organique et la tourbe" in texte(apt)
    and "Sol organique d'après Robertson" not in texte(apc), texte(apt)[-700:])
dto = mod(rtv["etat"], ["ouverte"], f"0/{jt}")["donnees"]
q_t = ct[jt]["qc"]
chk("sous la couche de tourbe dépliée : « sol organique d'après Robertson », et le geste est celui des sols organiques — "
    f"« Organique : M = 0,5 à 0,7 × q c = {C.nb(0.5 * q_t, 2)} à {C.nb(0.7 * q_t, 2)} MPa » — pas « Prudent : 1,5 × qc », qui ne l'est pas ici",
    "sol organique d'après Robertson (rapports de sondage : 0,5 à 0,7 × q c )" in texte(dto)
    and f"Organique : M = 0,5 à 0,7 × q c = {C.nb(0.5 * q_t, 2)} à {C.nb(0.7 * q_t, 2)} MPa" in texte(dto)
    and dto.count("sol-organique") == 1 and "Prudent : M" not in texte(dto), texte(dto)[:900])
rto = mod(mod(rtv["etat"], ["ouverte"], f"0/{jt}")["etat"], ["sondages", 0, "couches", jt, "organique"], 1)
cto = rto["etat"]["fondations"][0]["sondages"][0]["couches"][jt]
chk("… ce geste pose M = 0,5 · qc et M haut = 0,7 · qc sur la couche (le bouton s'efface : c'est fait) ; k baisse ; sans pointe, il le dit",
    rto["message"] is None and cto["M"] == round(0.5 * q_t, 3) and cto["M_haut"] == round(0.7 * q_t, 3) and "sol-organique" not in rto["donnees"]
    and k_tableau(rto["etat"]["fondations"][0]) < k_tableau(rtv["etat"]["fondations"][0])
    and "saisir d'abord la pointe" in (mod(mod(rtv["etat"], ["sondages", 0, "couches", jt, "qc"], "0")["etat"], ["sondages", 0, "couches", jt, "organique"], 1)["message"] or ""),
    (cto["M"], cto["M_haut"], rto["message"]))
chk("… une couche très molle SANS indice Ic (essai sans frottement, qc < 0,5 MPa) reçoit le même geste, en « Si organique »",
    "Si organique : M = 0,5 à 0,7 × q c" in texte(mod(ro["etat"], ["sondages", 0, "couches", 1, "qc"], "0,4")["donnees"])
    and "sol-organique" not in do)

# une couche entière sans frottement, le CSV, les vues
sans12 = "Profondeur (m);qc (MPa);fs (kPa)\n" + "\n".join(
    f"{z_:.2f};{q_:.3f};{0.0 if 5.3 < z_ <= 7.1 else f_:.1f}" for z_, q_, f_ in
    ((round(0.2 * i_, 2), 3.0, 90.0) for i_ in range(1, 51)))
rs_m = mod(semelle("1", "1", "1"), ["sondages", 0, "colle"], sans12)
aps = apercu_de(rs_m)
chk("un manchon MUET de 5,4 à 7,0 m (frottement nul) : sa couche est dite « sans module (frottement nul ou absent) », l'aperçu prévient qu'il sera "
    "à saisir — et le reste de l'essai est découpé et vérifié comme d'habitude",
    "sans module (frottement nul ou absent)" in texte(aps) and "Une couche n'a pas de module : le frottement y est nul ou absent" in texte(aps)
    and "Remplir le tableau" in aps and re.search(r"k s'y écarte de \d,\d %|k y est celui du calcul", texte(aps)) is not None, texte(aps)[-600:])
lien12 = re.search(r'download="CPT01_couches.csv" href="data:text/csv;charset=utf-8,([^"]+)"', apc)
csv12 = unquote(lien12.group(1)) if lien12 else ""
chk("le « CSV des couches » porte les couches VÉRIFIÉES, telles qu'elles iront au tableau (une ligne chacune : sol, Ic, qc, Rf, modules au "
    "millième, poids)",
    csv12.splitlines()[0] == "sondage;de_m;a_m;h_m;sol;Ic;qc_MPa;Rf_pct;M_bas_MPa;M_haut_MPa;gamma_kNm3" and len(csv12.splitlines()) == n_lig + 1
    and csv12.splitlines()[1].startswith("CPT01;0.00;1.00;1.00;Argile silteuse à argile;3.00;0.750;4.00;")
    and [float(x_.split(";")[8]) for x_ in csv12.splitlines()[1:]] == [c["M"] for c in c12], csv12[:300])
tab12 = next(v for v in rc["vues"] if v["cle"] == "import_tab")
chk("la vue « Découpage » liste ces mêmes couches et dit qu'elles sont coupées à l'assise et affinées pour la fondation ; la vue « Import » trace "
    "leurs limites", tab12["legende"] == f"{n_lig} couches découpées" and "coupées à l'assise, puis affinées pour la fondation : k y tient à 2 %" in texte(tab12["svg"])
    and "limites des couches découpées" in next(v["svg"] for v in rc["vues"] if v["cle"] == "import"), tab12["legende"])
svg_c12 = next(v["svg"] for v in rtv["vues"] if v["cle"] == "coupe")
chk("dans les dessins, une couche d'un essai à frottement porte le nom de son sol (« Sol organique, tourbe », « Sable propre à sable limoneux ») — "
    "plus le type que l'écran tirait des mots (« Tourbe », « Limon (loess) » pour ce sable)",
    "Sol organique, tourbe" in svg_c12 and "Sable propre à sable limoneux" in svg_c12 and "Limon (loess)" not in svg_c12, re.findall(r">([A-ZS][a-zé][^<]{8,50})<", svg_c12)[:8])

# mutations : ce que la section fige rougit si on le retire
with mute(M, "_valider_fs", R.valider_import):
    fm = mod(rc["etat"], ["sondages", 0, "import", "valider"], 1)["etat"]["fondations"][0]
    chk(f"mutation « l'ancien import (R.valider_import) » : k sort à {100 * (k_tableau(fm) / k_mesures_fs(fm) - 1):+.0f} % du calcul mesure par mesure",
        abs(k_tableau(fm) / k_mesures_fs(fm) - 1) > Q.TOLERANCE + 0.005 and len(fm["sondages"][0]["couches"]) == 1)
with mute(M, "ECART_ALERTE", 9.0):
    chk("mutation « pas de seuil d'alerte » : la fondation change sans que rien ne le dise",
        "ne résument plus" not in mod(mod(rd12["etat"], ["B"], "1")["etat"], ["L"], "1")["donnees"])
with mute(FR, "IC_ORGANIQUE", 9.9):
    chk("mutation « pas de seuil organique » : la tourbe passe sans avis", "Sol organique d'après Robertson" not in mod(semelle("2", "2", "1"), ["sondages", 0, "colle"], TOURBE)["donnees"])
with mute(FR, "TETE_MINI", 1e9):
    chk("mutation « la première mesure remonte à la surface » : le préforage reçoit un module, et plus rien ne prévient",
        "pas de mesure (préforage)" not in mod(semelle("1,5", "1,5", "0,8"), ["sondages", 0, "colle"], PREFORE)["donnees"])
for nom_, rep_ in (("frottement collé", rc), ("frottement versé", rv12), ("avis d'écart", rs12), ("préforage versé", rpv), ("tourbe versée", rtv),
                   ("tourbe dépliée, geste fait", rto), ("manchon muet", rs_m)):
    chk(f"… les vues de l'état « {nom_} » sont des SVG bien formés, sans NaN", not svgs_bien_formes(rep_), svgs_bien_formes(rep_))

# ================================================================== 13. l'assise saisie en cote
print("\n=== 13. L'assise en COTE : chaque sondage garde la cote de son terrain, et sa profondeur d'assise en découle (03/12/2026)")
from sol import cotes as CO  # noqa: E402


def rubrique(rep, cle="fo"):
    """Le HTML d'une rubrique du cadre Données (de son en-tête à la rubrique suivante)."""
    d_ = rep["donnees"]
    i_ = d_.index(f'data-sec="{cle}"')
    j_ = d_.find('data-sec="', i_ + 10)
    return d_[i_:j_ if j_ > 0 else len(d_)]


def labo_cote(terrain, n=60):
    """Le tableau d'un laboratoire (profondeur, COTE, qc, effort total) d'un sondage dont le terrain est à la cote ``terrain`` :
    le sol est le MÊME partout EN COTE — 1 MPa au-dessus de 79,00, puis 1,5 MPa de plus par mètre."""
    lignes = ["D\tTAW / DNG\tqc\tQt", "m\tm\tMPa\tKN"]
    for i_ in range(1, n + 1):
        z_ = round(0.2 * i_, 2)
        qc_ = 1.0 + 1.5 * max(0.0, 79.0 - (terrain - z_))
        lignes.append(f"{z_:.2f}\t{terrain - z_:.2f}\t{qc_:.2f}\t{qc_ * 2.7:.2f}".replace(".", ","))
    return "\n".join(lignes) + "\n"


chk("la note neuve porte l'assise en PROFONDEUR (celle de l'écran) : aucune cote ; la rubrique « Fondation » offre le choix « sous le terrain » / "
    "« en cote », le premier retenu, et garde le champ D",
    f0["cotes"] == {"actif": False, "assise": None, "terrains": {}, "attente": {}} and "cotes" in M.PROPRES
    and 'data-chemin="cotes/mode" data-sorte="choix" data-valeur="cote"' in d0 and 'class="on" data-chemin="cotes/mode" data-sorte="choix" data-valeur="profondeur"' in d0
    and 'data-chemin="D"' in d0 and 'data-chemin="cotes/assise"' not in d0, f0.get("cotes"))
rk = mod(e0, ["cotes", "mode"], "cote")
fk = rk["etat"]["fondations"][0]
chk("« en cote » sur la note neuve : l'assise est posée à la cote qui GARDE la profondeur saisie (terrain 0,00, assise −1,00) — k ne bouge pas ; "
    "le champ D laisse la place à la cote de l'assise et à celle du terrain du sondage, qui dit où l'assise y tombe",
    rk["message"] is None and fk["cotes"] == {"actif": True, "assise": -1.0, "terrains": {"1": 0.0}, "attente": {}} and fk["D"] == 1.0
    and 'data-chemin="D"' not in rk["donnees"] and 'data-chemin="cotes/assise"' in rk["donnees"] and 'data-chemin="cotes/terrains/1"' in rk["donnees"]
    and "assise à 1,00 m sous ce terrain" in texte(rubrique(rk)) and M.calculer(fk)["k"] == M.calculer(f0)["k"]
    and texte(rk["resultat"]).replace("assise à la cote −1,00", "à D = 1 m").replace(" · assise à 1,00 m", "") == t0
    and texte(rk["resultat"]).count(" · assise à 1,00 m") == 1, texte(rubrique(rk))[:500])

# quatre sondages d'un laboratoire, des terrains étagés sur 38 cm, une dalle de 6,3 × 17,5 m à la cote 78,50
TERRAINS = [80.72, 80.55, 80.90, 80.52]
e13 = e0
for ch_, v_ in ((["B"], "6,3"), (["L"], "17,5"), (["D"], "2,22"), (["q"], "60")):
    e13 = mod(e13, ch_, v_)["etat"]
for i_, t_ in enumerate(TERRAINS):
    if i_:
        e13 = mod(e13, ["sondages", "+"], 1)["etat"]
    rcol = mod(e13, ["sondages", i_, "colle"], labo_cote(t_))
    if i_ == 0:
        chk("le tableau d'un laboratoire collé : la cote de son terrain (80,72) est gardée EN ATTENTE pour ce sondage, le temps que l'essai soit versé",
            rcol["etat"]["fondations"][0]["cotes"]["attente"] == {"1": 80.72} and rcol["etat"]["fondations"][0]["cotes"]["terrains"] == {},
            rcol["etat"]["fondations"][0]["cotes"])
    e13 = mod(rcol["etat"], ["sondages", i_, "import", "valider"], 1)["etat"]
fp13 = e13["fondations"][0]
chk("versés au tableau, les quatre sondages ont CHACUN la cote de leur terrain — même en profondeur, où elle ne sert pas encore",
    fp13["cotes"] == {"actif": False, "assise": None, "terrains": {"1": 80.72, "2": 80.55, "3": 80.9, "4": 80.52}, "attente": {}}, fp13["cotes"])
k_prof = [x["k_bas"] for x in M.calculer(fp13)["res"]["scia"]]
rc13 = mod(e13, ["cotes", "mode"], "cote")
fc13 = rc13["etat"]["fondations"][0]
res13 = M.calculer(fc13)["res"]
k_cote = [x["k_bas"] for x in res13["scia"]]
seuls13 = [R.resultats_profil(dict(moteur_de(fc13), D=d_, sondages=[s_]))["scia"][0] for s_, d_ in zip(moteur_de(fc13)["sondages"], [2.22, 2.05, 2.4, 2.02])]
chk("« en cote » : l'assise part de la cote qui garde la profondeur sous le PREMIER sondage (80,72 − 2,22 = 78,50) ; chaque sondage est alors "
    "calculé à SA profondeur — 2,22 / 2,05 / 2,40 / 2,02 m — et son k est celui du moteur, seul, à cette profondeur",
    fc13["cotes"]["actif"] and fc13["cotes"]["assise"] == 78.5 and res13["assises"] == [2.22, 2.05, 2.4, 2.02]
    and res13["scia"] == seuls13 and [r_["D"] for r_ in res13["resultats"]] == [2.22, 2.05, 2.4, 2.02], (fc13["cotes"], res13["assises"]))
etal = lambda ks: max(ks) / min(ks) - 1.0  # noqa: E731
chk(f"un MÊME sol en cote sous quatre terrains — AVANT (2,22 m sous chacun : la dalle serait à 78,50 / 78,33 / 78,68 / 78,30) : k bas de "
    f"{min(k_prof):.2f} à {max(k_prof):.2f} MN/m³, {100 * etal(k_prof):.0f} % d'étalement ; MAINTENANT (assise à 78,50) : {min(k_cote):.2f} à {max(k_cote):.2f}, "
    f"{100 * etal(k_cote):.0f} %", etal(k_prof) > 0.10 and etal(k_cote) < etal(k_prof) / 2 and k_cote[0] == k_prof[0], (k_prof, k_cote))
tfo = texte(rubrique(rc13))
chk("la rubrique « Fondation » montre la cote de l'assise et, pour chaque sondage, la cote de son terrain et la profondeur où l'assise y tombe",
    all(f'data-chemin="cotes/terrains/{i_}"' in rc13["donnees"] for i_ in (1, 2, 3, 4)) and rubrique(rc13).count('class="hint sol-cote"') == 4
    and all(f"assise à {x_} m sous ce terrain" in tfo for x_ in ("2,22", "2,05", "2,40", "2,02")) and "assise 78,50" in tfo, tfo[:700])
chk("… chaque rubrique de sondage redit où il est (« Terrain à la cote 80,55 · assise à 2,05 m sous ce terrain ») et marque l'assise à SA profondeur ; "
    "la tête du résultat dit « assise à la cote 78,50 », plus « à D = »",
    "Terrain à la cote 80,55 · assise à 2,05 m sous ce terrain" in texte(rc13["donnees"]) and "assise de la fondation · 2,05 m" in texte(rc13["donnees"])
    and "assise de la fondation · 2,40 m" in texte(rc13["donnees"]) and "semelle 6,3 × 17,5 m assise à la cote 78,50 · q = 60 kPa" in texte(rc13["resultat"])
    and "à D =" not in texte(rc13["resultat"]) and "assise à la cote 78,50" in M.page_resultats(rc13["etat"])["phrase"], texte(rc13["resultat"])[:200])
tr13, pg13 = texte(rc13["resultat"]), M.page_resultats(rc13["etat"])
chk("en cote, chaque ligne « À encoder dans SCIA » dit la profondeur d'assise de SON sondage (2,22 / 2,05 / 2,40 / 2,02 m) — à l'écran ET dans la page "
    "que reprend le Générateur SAF, mot pour mot ; en profondeur, la ligne d'avant, sans rien de plus",
    [l_[1].split(" · ")[-1] for l_ in pg13["blocs"][0]["lignes"]] == ["assise à 2,22 m", "assise à 2,05 m", "assise à 2,40 m", "assise à 2,02 m"]
    and all(texte(l_[1]) in tr13 for l_ in pg13["blocs"][0]["lignes"])
    and "· assise à" not in texte(req(module="sol", action="calculer", etat=e13)["resultat"])
    and all("assise à" not in l_[1] for l_ in M.page_resultats(e13)["blocs"][0]["lignes"]), [l_[1] for l_ in pg13["blocs"][0]["lignes"]])
snd13 = next(v for v in rc13["vues"] if v["cle"] == "sondages")
snd_p = next(v["svg"] for v in req(module="sol", action="calculer", etat=e13)["vues"] if v["cle"] == "sondages")
chk("la vue « Sondages » cale les colonnes sur leur cote : l'assise y est UN trait (« assise 78,50 »), chaque sondage porte la cote de son "
    "terrain ; en profondeur, le dessin d'avant (« même échelle des profondeurs », « assise 2,22 m »)",
    "calés sur leur cote" in snd13["svg"] and CD.pc(snd13["svg"]).count("assise 78,50") == 1 and all(C.fr(t_, 2) in snd13["svg"] for t_ in TERRAINS)
    and snd13["legende"].startswith("calés sur leur cote")
    and "même échelle des profondeurs" in snd_p and "assise 2,22 m" in snd_p, (snd13["legende"], re.findall(r">(assise[^<]*)<", snd13["svg"] + snd_p)))


def tetes(svg):
    """Le haut de chaque colonne du dessin « Sondages » (le plus petit y de ses rectangles), de gauche à droite."""
    par_x = {}
    for x_, y_ in re.findall(r'<rect x="([0-9.]+)" y="([0-9.]+)" width="[0-9.]+" height="[0-9.]+" fill="[^"]+" stroke="#000"', svg):
        par_x[float(x_)] = min(par_x.get(float(x_), 1e9), float(y_))
    return [par_x[x_] for x_ in sorted(par_x)]


t13, tp13 = tetes(CD.pc(snd13["svg"])), tetes(CD.pc(snd_p))
chk("… ce que l'ŒIL y voit : en cote, le haut de chaque colonne descend de ce que son terrain a de moins que le plus haut (CPT03, 80,90) — 18, 35 et "
    "38 cm, à l'échelle du dessin ; en profondeur, les quatre colonnes partent du même trait",
    len(t13) == 4 and t13[2] == min(t13) and t13[2] < t13[0] < t13[1] < t13[3]
    and abs((t13[0] - t13[2]) / (t13[3] - t13[2]) - 0.18 / 0.38) < 0.02 and abs((t13[1] - t13[2]) / (t13[3] - t13[2]) - 0.35 / 0.38) < 0.02
    and len(tp13) == 4 and max(tp13) - min(tp13) < 1e-9, (t13, tp13))
chk("… et l'axe s'y lit en COTES (« Cote [m] », des niveaux ronds : 80, 78, 76…), plus en profondeur ; en profondeur, l'axe d'avant",
    ">Cote [m]</text>" in snd13["svg"] and "Profondeur sous" not in snd13["svg"] and all(f">{v_}</text>" in snd13["svg"] for v_ in ("80", "78", "76", "70"))
    and ">82</text>" not in snd13["svg"] and ">Profondeur sous le TN [m]</text>" in snd_p and "Cote [m]" not in snd_p,
    re.findall(r">([0-9−-]+)</text>", snd13["svg"])[:12])
ra13 = mod(rc13["etat"], ["cotes", "assise"], "78")
chk("la cote de l'assise change (78,00) : chaque profondeur suit (2,72 / 2,55 / 2,90 / 2,52 m)",
    ra13["message"] is None and M.calculer(ra13["etat"]["fondations"][0])["res"]["assises"] == [2.72, 2.55, 2.9, 2.52])
# (lot DH, étape 5, point 10 bis) une profondeur qui se déduit de deux cotes saisies s'écrit comme elles : « 0,88 m » se lisait à côté
# de « −0,875 » (la cote) et de « D = 0,875 m » (la semelle) — les données, le détail d'un sondage et la ligne à encoder
rm13 = mod(rc13["etat"], ["cotes", "assise"], "78,125")
_tm13 = texte(rm13["donnees"]) + " " + texte(rm13["resultat"])
chk("une assise au MILLIMÈTRE (cote 78,125 sous 80,72 / 80,55 / 80,90 / 80,52) : la profondeur s'écrit comme les cotes, partout « 2,595 m » — ni « 2,60 », "
    "ni « 2,59 »", rm13["message"] is None and "assise à 2,595 m sous ce terrain" in _tm13 and "· assise à 2,595 m" in texte(rm13["resultat"])
    and not re.search(r"assise à 2,(?:59|60|6)(?!\d)", _tm13), re.findall(r"assise à [\d,]+ m", _tm13)[:8])
rdc = mod(rc13["etat"], ["sondages", 1, "redecouper"], 1)
chk("« Redécouper l'essai » en cote : l'aperçu coupe ce sondage à SA profondeur (2,05 m), pas à celle de la fondation",
    "assise de la fondation · 2,05 m" in texte(apercu_de(rdc)) and "· 2,22 m" not in texte(apercu_de(rdc)), texte(apercu_de(rdc))[:400])
# un essai en attente, en cote : SA cote compte pour SON aperçu, pas pour les couches déjà au tableau
rat = mod(rc13["etat"], ["sondages", 0, "colle"], labo_cote(81.50))
fat = rat["etat"]["fondations"][0]
chk("un nouvel essai collé sur un sondage déjà rempli, terrain à 81,50 : son APERÇU est coupé à 3,00 m (81,50 − 78,50) ; les couches du tableau, "
    "elles, restent calculées avec leur terrain (80,72) tant qu'il n'est pas versé — puis le terrain du sondage devient 81,50",
    fat["cotes"]["attente"] == {"1": 81.5} and fat["cotes"]["terrains"]["1"] == 80.72 and "assise de la fondation · 3,00 m" in texte(apercu_de(rat))
    and M.calculer(fat)["res"]["assises"][0] == 2.22
    and mod(rat["etat"], ["sondages", 0, "import", "valider"], 1)["etat"]["fondations"][0]["cotes"] == dict(fc13["cotes"], terrains=dict(fc13["cotes"]["terrains"], **{"1": 81.5})),
    fat["cotes"])
chk("… « Abandonner » oublie la cote en attente", mod(rat["etat"], ["sondages", 0, "import", "annuler"], 1)["etat"]["fondations"][0]["cotes"] == fc13["cotes"])
# le terrain sous l'assise
rh13 = mod(rc13["etat"], ["cotes", "terrains", "2"], "78")
chk("un terrain SOUS l'assise (CPT02 à 78,00 pour une assise à 78,50) : la saisie est acceptée — on tape les cotes l'une après l'autre —, mais la note "
    "passe « à compléter », la rubrique le dit sur la ligne du sondage et le résultat en tête",
    rh13["message"] is None and rh13["resume"]["niveau"] == "c" and "terrain sous l'assise" in texte(rubrique(rh13))
    and "CPT02 : son terrain (cote 78,00) est SOUS l'assise (cote 78,50)" in texte(rh13["resultat"]) and rc13["resume"]["niveau"] == "i", rh13["resume"])
chk("les refus : un mode inconnu, une cote qui n'est pas un nombre, une cote hors de ±10 000 m, un sondage qui n'existe pas — chacun avec sa raison, la note intacte",
    mod(rc13["etat"], ["cotes", "mode"], "x")["message"] == "Assise : « sous le terrain » ou « en cote »"
    and (mod(rc13["etat"], ["cotes", "assise"], "abc")["message"] or "").startswith("Saisie refusée")
    and "entre −10\u202f000 et 10\u202f000 m" in (mod(rc13["etat"], ["cotes", "assise"], "20000")["message"] or "")
    and mod(rc13["etat"], ["cotes", "terrains", "9"], "80")["message"] == "Sondage inconnu"
    and mod(rc13["etat"], ["cotes", "assise"], "abc")["etat"] == rc13["etat"], mod(rc13["etat"], ["cotes", "assise"], "20000")["message"])
rcp = mod(rc13["etat"], ["sondages", 2, "copie"], 1)
rsu = mod(rc13["etat"], ["sondages", 1, "-"], 1)
rpl = mod(rc13["etat"], ["sondages", "+"], 1)
chk("un sondage COPIÉ part du même terrain (80,90) ; un sondage supprimé emporte le sien ; un sondage ajouté en cote reçoit celui du premier (80,72)",
    rcp["etat"]["fondations"][0]["cotes"]["terrains"]["5"] == 80.9 and "2" not in rsu["etat"]["fondations"][0]["cotes"]["terrains"]
    and len(rsu["etat"]["fondations"][0]["cotes"]["terrains"]) == 3 and rpl["etat"]["fondations"][0]["cotes"]["terrains"]["5"] == 80.72,
    rcp["etat"]["fondations"][0]["cotes"])
rp13 = mod(rc13["etat"], ["cotes", "mode"], "profondeur")
chk("retour « sous le terrain » : la profondeur saisie (2,22 m) revient, commune à tous ; les cotes sont gardées pour la prochaine fois",
    rp13["etat"]["fondations"][0]["D"] == 2.22 and [x["k_bas"] for x in M.calculer(rp13["etat"]["fondations"][0])["res"]["scia"]] == k_prof
    and rp13["etat"]["fondations"][0]["cotes"] == dict(fc13["cotes"], actif=False) and 'data-chemin="D"' in rp13["donnees"])
chk("une note d'AVANT (sans cotes) se relit en profondeur ; des cotes abîmées (un texte, une cote démesurée) : les défauts, ou un refus qui le dit",
    M.normaliser({"version": 1, "fondations": [moteur_de(f0)], "actif": 0})["fondations"][0]["cotes"] == f0["cotes"]
    and M.normaliser({"version": 1, "fondations": [dict(f0, cotes="x")], "actif": 0})["fondations"][0]["cotes"] == f0["cotes"]
    and "Cote de l'assise" in str(req(module="sol", action="calculer", etat={"version": 1, "fondations": [dict(f0, cotes={"actif": True, "assise": 1e9})], "actif": 0})),
    str(req(module="sol", action="calculer", etat={"version": 1, "fondations": [dict(f0, cotes={"actif": True, "assise": 1e9})], "actif": 0}))[:200])
with mute(M, "_assise", lambda f_, s_, attente=False: float(f_["D"])):
    chk("mutation « tous les sondages à la profondeur de la fondation » : en cote, k n'est plus celui de chaque sondage à sa profondeur",
        M.calculer(fc13)["res"]["scia"] != seuls13)
with mute(M, "_hors_sol", lambda f_: []):
    chk("mutation « un terrain sous l'assise ne dit rien » : le résultat n'en dit plus rien",
        "SOUS l'assise" not in texte(mod(rc13["etat"], ["cotes", "terrains", "2"], "78")["resultat"]))
for nom_, rep_ in (("note neuve en cote", rk), ("quatre sondages en cote", rc13), ("terrain sous l'assise", rh13), ("essai en attente, en cote", rat)):
    chk(f"… les vues de l'état « {nom_} » sont des SVG bien formés, sans NaN", not svgs_bien_formes(rep_), svgs_bien_formes(rep_))

# ------------------------------------------------------------------ (lot DH, étape 4, P11 — K5.3d/K4.9, D9 a) les saisies relues
# (décision du bureau du 19/12/2026) le dessin du sol sur l'arrondi commun ; une COTE saisie telle que saisie, au moins au
# centimètre ; le MODULE d'une couche selon sa nature — saisi tel que gardé, calculé par la règle du dessin


def _vue(rep, cle):
    return texte(next(v["svg"] for v in rep["vues"] if v["cle"] == cle))


r_m = mod(e0, ["sondages", 0, "couches", 1, "M"], "37,125")
r_cal = mod(mod(mod(e0, ["D"], "2")["etat"], ["sondages", 0, "colle"], COLLE_QC)["etat"], ["sondages", 0, "import", "valider"], 1)
f_cal = r_cal["etat"]["fondations"][0]
r_cal2 = mod(r_cal["etat"], ["sondages", 0, "couches", 2, "M"], "3,325")
chk("un module SAISI s'écrit tel que gardé dans les dessins (coupe : « M = 37,125 MPa » ; il s'écrivait « 37 », la règle du dessin) ; "
    "un module CALCULÉ (M = a × qc d'un essai versé au tableau) garde la règle du dessin (« 3,3 – 5 MPa » pour 3,3 – 4,95) ; tapé à la "
    "main sur une couche versée, il redevient une saisie (« 3,325 »), et la note le garde (« modules »)",
    "M = 37,125 MPa" in _vue(r_m, "coupe") and "M = 3,3 – 5 MPa" in _vue(r_cal, "coupe") and "4,95" not in _vue(r_cal, "coupe")
    and f_cal.get("modules", {}).get(str(f_cal["sondages"][0]["id"])) is not None
    and "M = 3,325" in _vue(r_cal2, "coupe") and r_cal2["etat"]["fondations"][0]["modules"][str(f_cal["sondages"][0]["id"])][2] is True,
    (_vue(r_m, "coupe")[:300], _vue(r_cal, "coupe")[:300]))
chk("… une note qui n'a rien changé ne garde pas la nature (elle est celle que chaque couche dit d'elle-même) : la note neuve est "
    "identique, une couche ajoutée puis tapée aussi", "modules" not in e0["fondations"][0]
    and "modules" not in mod(mod(e0, ["sondages", 0, "couches", "+"], 1)["etat"], ["sondages", 0, "couches", 3, "M"], "12")["etat"]["fondations"][0])
r_cn = mod(mod(e0, ["cotes", "mode"], "cote")["etat"], ["cotes", "assise"], "-0,875")
chk("une COTE saisie telle que saisie, au moins au centimètre, avec le signe « − » (« assise à la cote −0,875 » ; elle s'écrivait "
    "« -0,88 ») ; la case garde « - » ; le terrain « 0,00 »",
    "assise à la cote −0,875" in texte(r_cn["resultat"]) and "−0,875" in _vue(r_cn, "coupe") + texte(r_cn["resultat"])
    and 'data-chemin="cotes/assise"' in r_cn["donnees"] and 'value="-0,875"' in r_cn["donnees"],
    texte(r_cn["resultat"])[:300])
chk("le dessin du sol arrondit comme l'écran (demi vers l'extérieur, commun.saisie) : DS.nombre(2,675 ; 2) = « 2,68 » s'il le faut, "
    "DS.nombre(0,125 ; 2) = « 0,13 » (« 0,12 » au pair) ; une cote saisie DS._cote(50,405) = « 50,405 », DS._cote(78,5) = « 78,50 »",
    DS.nombre(0.125, 2) == "0,13" and DS._cote(50.405) == "50,405" and DS._cote(78.5) == "78,50" and DS._cote(-0.875) == "−0,875",
    (DS.nombre(0.125, 2), DS._cote(50.405), DS._cote(78.5)))
with mute(DS, "_module", lambda x, M_: DS.module(M_)):
    chk("mutation « le module saisi écrit par la règle du dessin » : la coupe dit « 37 » pour 37,125",
        "M = 37,125 MPa" not in _vue(mod(e0, ["sondages", 0, "couches", 1, "M"], "37,125"), "coupe"))
with mute(M, "_c", lambda x: C.fr(x, 2)):
    chk("mutation « la cote saisie écrite en résultat » (api_web/sol._c) : l'en-tête dit « −0,88 »",
        "assise à la cote −0,875" not in texte(mod(mod(e0, ["cotes", "mode"], "cote")["etat"], ["cotes", "assise"], "-0,875")["resultat"]))


# (lot DH, étape 4, P11 — D9 a ; vu au regel des photos) le tableau des TRANCHES de la fenêtre d'un sondage écrit le module
# selon sa nature : saisi tel que saisi, au dixième au moins (« 22,0 », « 37,125 ») ; calculé au dixième, comme les autres
# colonnes calculées (``nb`` l'écrivait à trois décimales, « 3,145 » pour un a × q_c)
def _col_M(rep):
    """La colonne « M [MPa] » des tableaux des tranches de la réponse (fenêtres des sondages)."""
    out = []
    for tab in re.findall(r'<table class="sol-tab sol-tr">.*?</table>', rep["volets"], re.S):
        for ligne in re.findall(r"<tr>(.*?)</tr>", tab.split("<tbody>", 1)[-1], re.S):
            cases = re.findall(r"<td[^>]*>(.*?)</td>", ligne, re.S)
            if len(cases) == 7:
                out.append(texte(cases[4]))
    return out


def _verse(colle):
    """La note neuve, assise à 2 m, l'essai ``colle`` collé puis versé au tableau (des modules CALCULÉS, a × q_c)."""
    return mod(mod(mod(e0, ["D"], "2")["etat"], ["sondages", 0, "colle"], colle)["etat"], ["sondages", 0, "import", "valider"], 1)


# (l'essai de la section 11, chaque q_c relevé de 0,03 MPa : des modules a × q_c qui ne tombent pas sur le dixième, 3,345…)
COLLE_QC_NR = "\n".join(f"{z:.2f};{q + (0.03 if q > 0.01 else 0.0):.2f}".replace(".", ",") for z, q in QCS)
m_sai, m_cal = _col_M(r_m), _col_M(_verse(COLLE_QC_NR))
chk("tableau des tranches : un module SAISI tel que saisi, au dixième au moins (« 37,125 », « 22,0 ») ; un module CALCULÉ (essai "
    "versé, a × q_c hors du dixième) au dixième, jamais plus", "37,125" in m_sai and "22,0" in m_sai and bool(m_cal)
    and all(re.fullmatch(r"\d+,\d", x) for x in m_cal), (m_sai[:8], m_cal[:8]))
with mute(M, "_M_tranche", lambda M_, saisi: C.nb(M_)):
    m_mut = _col_M(_verse(COLLE_QC_NR))
chk("mutation « le module des tranches écrit par nb » (trois décimales pour un résultat) : un module calculé à plus d'une décimale "
    "reparaît, le contrôle rougit", any(not re.fullmatch(r"\d+,\d", x) for x in m_mut), m_mut[:8])

# ---- (25/12/2026, charte E27) le pied du résultat : ce qui DEMANDE quelque chose reste lu — les deux bornes à vérifier, où se fait
# le tassement, « Valeurs de pré-dimensionnement. Se référer au rapport géotechnique… » — ; ce qui EXPLIQUE se replie sous une
# ligne (commun.hypotheses) : pourquoi une valeur unique, pourquoi zoner, pourquoi encadrer. (Avant : quatre paragraphes.)

def pied_sol(rep):
    """(les messages lus du résultat, les lignes du volet replié, ce qui reste du résultat hors du volet)"""
    res = rep["resultat"]
    v = REPLI.search(res)
    return ([texte(x) for x in re.findall(r'<div class="msg(?: grave)?">(.*?)</div>', res, re.S)], AIDE.findall(v.group(3)) if v else None,
            REPLI.sub("", res), v)


msgs_n, replis_n, hors_n, v_n = pied_sol(r0)
avis_sol = f"{M.PIED_QUOI} {M.PIED_RENVOI}"
chk("la note neuve (une valeur unique) : restent lus « Où se fait le tassement… » et « Valeurs de pré-dimensionnement. Se référer au rapport "
    "géotechnique et à l'EN 1997… » ; repliés sous « Hypothèses et limites · 3 » : pourquoi une valeur unique, pourquoi zoner, pourquoi encadrer — "
    "et nulle part ailleurs dans le résultat ; le volet finit le corps",
    v_n is not None and (v_n.group(1), v_n.group(2)) == ("Hypothèses et limites", "3") and replis_n == [M.VALEUR_UNIQUE, M.WINKLER_RIVE, M.PIED_POURQUOI]
    and len(msgs_n) == 2 and msgs_n[0].startswith("Où se fait le tassement") and msgs_n[1] == avis_sol
    and f'<div class="msg"><b>{M.PIED_QUOI}</b> {M.PIED_RENVOI}</div>' in hors_n
    and not any(x in hors_n for x in (M.VALEUR_UNIQUE, M.WINKLER_RIVE, M.PIED_POURQUOI)) and r0["resultat"][v_n.end():] == "</div>",
    (msgs_n, replis_n))
msgs_h, replis_h, hors_h, v_h = pied_sol(rh)
chk("deux bornes : « La dalle doit être vérifiée aux DEUX bornes… » reste LU (c'est une consigne) ; le volet replie pourquoi zoner et pourquoi "
    "encadrer (2) ; plus de « Valeur unique »",
    v_h is not None and v_h.group(2) == "2" and replis_h == [M.WINKLER_RIVE, M.PIED_POURQUOI] and M.DEUX_BORNES in msgs_h and msgs_h[-1] == avis_sol
    and M.VALEUR_UNIQUE not in rh["resultat"], (msgs_h, replis_h))
vus_m = {}
for m_ in ("rapide", "theories", "abaque", "plat"):
    ms, rp, _, v_ = pied_sol(mod(e0, ["mode"], m_))
    vus_m[m_] = (rp, bool(ms) and ms[-1] == avis_sol, v_ is not None and v_.group(2))
chk("les quatre outils (k = q / w, théories, abaque, plat) : l'avertissement de pré-dimensionnement reste lu, son pourquoi replié (1)",
    all(v == ([M.PIED_POURQUOI], True, "1") for v in vus_m.values()), vus_m)
chk("une seule source : la phrase entière (« PIED », celle que reprend le Générateur SAF) est la somme des trois phrases nommées, et la page "
    "de résultats la garde entière ; la fenêtre du zonage dit toujours pourquoi zoner, à son pied",
    M.PIED == f"{M.PIED_QUOI} {M.PIED_POURQUOI} {M.PIED_RENVOI}" and M.page_resultats(e0)["messages"][-1] == M.PIED
    and f'<div class="sol-note">{M.WINKLER_RIVE}</div>' in r0["volets"], M.page_resultats(e0)["messages"][-1])
with mute(M, "VALEUR_UNIQUE", ""):
    chk("mutation « pourquoi une valeur unique n'est plus dit » : le contrôle rougit", pied_sol(neuf())[1] != replis_n)
with mute(C, "hypotheses", lambda lignes, titre="Hypothèses et limites": "".join(C.message(x) for x in lignes if x)):
    chk("mutation « les explications reviennent en clair sous les blocs » : le contrôle rougit", pied_sol(neuf())[1] is None and len(pied_sol(neuf())[0]) == 5)

print("=== (27/12/2026, réunion de l'étape 5) la coupe : « TN » ne s'écrit pas sur « D = … » — et sa mutation")
# Le harnais a TROUVÉ, au téléphone, avec la police de secours : « D = 0,25 » / « TN » se touchent (encre commune) sous un radier de 40 m
# assis à 0,25 m. « TN », posé le dernier, n'avait que deux places : prises l'une par « D = 0,25 », l'autre par le dessin, il
# retombait sur la première. Il est posé avant « D = … », qui a ses douze places et une de plus.
import types  # noqa: E402


def boites_coupe(rep):
    """{composition : {texte : (x1, y1, x2, y2)}} de « TN » et de « D = … » dans la coupe d'une réponse, à leur largeur PRUDENTE."""
    out = {}
    svg_ = next(v_["svg"] for v_ in rep["vues"] if v_["cle"] == "coupe")
    for cl_, corps_ in re.findall(r'<svg class="(dx-[lme])[^"]*"[^>]*>(.*?)</svg>', svg_, re.S):
        for attrs_, t_ in re.findall(r"<text ([^>]*)>(.*?)</text>", corps_, re.S):
            t_ = re.sub(r"<[^>]+>", "", t_)
            if t_ != "TN" and not t_.startswith("D = "):
                continue
            a_ = dict(re.findall(r'([\w-]+)="([^"]*)"', attrs_))
            fs_, x_, y_ = float(a_["font-size"]), float(a_["x"]), float(a_["y"])
            w_ = C.largeur_ecran(t_, fs_, "font-weight" in a_)
            x0_ = x_ if a_.get("text-anchor") == "start" else (x_ - w_ if a_.get("text-anchor") == "end" else x_ - w_ / 2)
            out.setdefault(cl_, {})[t_] = (x0_, y_ - 0.8 * fs_, x0_ + w_, y_ + 0.2 * fs_)
    return out


def tn_sur_d(etat):
    """Les compositions de la coupe de ``etat`` où « TN » et « D = … » se recouvrent ; et le nombre de compositions lues."""
    rep_ = req(module="sol", action="calculer", etat=copy.deepcopy(etat))
    b_ = boites_coupe(rep_)
    sur_ = [cl_ for cl_, d_ in b_.items() for t_, bd_ in d_.items() if t_ != "TN" and "TN" in d_
            and bd_[0] < d_["TN"][2] and d_["TN"][0] < bd_[2] and bd_[1] < d_["TN"][3] and d_["TN"][1] < bd_[3]]
    return sur_, sum(1 for d_ in b_.values() if len(d_) == 2)


e_rad = neuf()["etat"]
for ch_, v_ in (("L", "60"), ("B", "40"), ("D", "0,25"), ("q", "35")):
    e_rad = mod(e_rad, [ch_], v_)["etat"]
ETATS_TN = {"un radier de 40 m assis à 0,25 m": e_rad, "la note neuve": neuf()["etat"],
            "une semelle de 0,2 m assise à 4,875 m": mod(mod(neuf()["etat"], ["B"], "0,2")["etat"], ["D"], "4,875")["etat"]}
for nom_, e_ in ETATS_TN.items():
    sur_, lues_ = tn_sur_d(e_)
    chk(f"la coupe, {nom_} : « TN » et « D = … » ne se recouvrent dans aucune de ses compositions ({lues_} lues, à la largeur prudente)",
        lues_ >= 2 and not sur_, (lues_, sur_))
src_ds = open(DS.__file__, encoding="utf-8").read()
ligne_tn = '    etiquettes.append(etiquette("TN", 12, [(xg + 6, Y(0) - 7, "start"), (xd - 6, Y(0) - 7, "end")]))\n'
fin_ds = "    out += etiquettes\n    return _svg(ident, LW, max(bas), \"\".join(out), \"Coupe de la semelle sur le profil\", _hachures(ident))\n"
chk("la source à muter : la ligne de « TN » et la fin de la coupe y sont, une fois chacune", src_ds.count(ligne_tn) == 1 and src_ds.count(fin_ds) == 1,
    (src_ds.count(ligne_tn), src_ds.count(fin_ds)))
mute_ds = types.ModuleType("api_web.dessin_sol")
mute_ds.__file__, mute_ds.__package__ = DS.__file__, "api_web"
exec(compile(src_ds.replace(ligne_tn, "").replace(fin_ds, ligne_tn + fin_ds), DS.__file__, "exec"), mute_ds.__dict__)
with mute(M, "DS", mute_ds):
    sur_, lues_ = tn_sur_d(e_rad)
chk("mutation « TN posé le dernier » : sous le radier, « TN » retombe sur « D = 0,25 » — le contrôle rougit", bool(sur_), (lues_, sur_))
sur_, lues_ = tn_sur_d(e_rad)
chk("témoin : la mutation retirée, la coupe du radier est de nouveau bonne", lues_ >= 2 and not sur_, (lues_, sur_))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
