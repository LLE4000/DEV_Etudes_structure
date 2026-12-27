# -*- coding: utf-8 -*-
"""L'écran « Maturité du béton » du site (api_web/age.py), refait le 10/11/2026 : l'écran = le moteur.

  1. La note neuve se lit d'un coup d'œil (« Décoffrage · 21 MPa : J + 10,8 ») ; les quatre rubriques, la colonne
     compacte, la première rubrique seule ouverte.
  2. Chaque nombre et chaque date affichés = le moteur (``beton.maturite.moteur.calculer``), sur des coulages variés :
     le verdict, chaque ligne des blocs « Objectifs », « Températures », « Essai », le tableau jour par jour, la
     courbe (ses repères), le sélecteur de classe.
  3. Les fenêtres de calcul : chaque ligne « symbole = expression = valeurs = résultat » est RÉÉVALUÉE à partir des
     valeurs affichées (petit interpréteur : exp, ln, √, max).
  4. Les saisies : chaque champ relié à l'état ; chaque refus avec un message qui nomme le champ, l'état intact ; les
     effets de bord (mode de la cible, durcissement, objectifs ajoutés / retirés, modèles).
  5. Le sélecteur de classe (✓ la classe du coulage, ★ la plus petite qui tient l'âge prévu, aucune sans âge prévu).
  6. La note d'avant (version 1) : noms gardés, coulages neufs, l'avis dit une fois ; l'échappement d'un nom piégé.
  7. Pureté : le module se charge et calcule sans numpy, streamlit, matplotlib, pandas, requests.
  8. La météo du lieu (le faux Open-Meteo : aucun réseau) : le plan du bouton, l'import gardé, les refus.
  9. MUTATIONS de l'écran : une mise en forme fautive (l'échéance tronquée au jour, nominal et prudent confondus, un
     taux recopié…) fait rougir les contrôles du § 2.

    python3.12 tests/test_api_web_age.py
"""
import copy
import datetime as _dt
import html
import json
import math
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import faux_open_meteo as FO  # noqa: E402  (tests/ : le faux Open-Meteo)
from api_web import age as A  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import routeur as R  # noqa: E402
from beton.maturite import entree as EN  # noqa: E402
from beton.maturite import lois as L  # noqa: E402
from beton.maturite import meteo as MT  # noqa: E402
from beton.maturite import moteur as M  # noqa: E402

OK, KO = [], []
NB = C.NBSP


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def req(**k):
    return json.loads(R.traiter(json.dumps(k)))


def note(*coulages, actif=0):
    return {"version": 2, "coulages": [EN.normaliser(c) for c in coulages], "actif": actif}


def coulage(nom="Coulage 1", **k):
    """Un coulage neuf modifié : « temperature__T » écrit dans le groupe « temperature »."""
    e = EN.nouvel_element(nom)
    for cle, v in k.items():
        a, _, b = cle.partition("__")
        if b:
            e[a][b] = v
        else:
            e[a] = v
    return EN.normaliser(e)


def objectif(nom, **k):
    o = EN.nouvel_objectif(nom)
    o.update(k)
    return o


def calc(etat):
    out = req(module="age", action="calculer", etat=copy.deepcopy(etat))
    assert out["ok"], out
    return out


def saisir(etat, chemin, valeur):
    out = req(module="age", action="modifier", etat=copy.deepcopy(etat), chemin=chemin.split("/") if isinstance(chemin, str) else chemin,
              valeur=valeur)
    assert out["ok"], out
    return out


# (25/12/2026, charte E27) la méthode et ce qui n'est pas couvert : REPLIÉS sous une ligne, au pied (commun.hypotheses)
REPLI = re.compile(r'<details class="et-volet hyps" data-volet="hypotheses"><summary><span class="t">([^<]*)</span><span class="r">(\d+)</span>'
                   r'<svg\b.*?</svg></summary><div class="et-volet-c">(.*?)</div></details>', re.S)
AIDE = re.compile(r'<div class="hint">(.*?)</div>', re.S)


def texte(h):
    """Le texte d'un fragment HTML, sans balises ni entités, les espaces insécables gardées."""
    return html.unescape(re.sub(r"<[^>]+>", "", h))


def plat(h):
    """… et ses espaces (insécables comprises) ramenées à une espace simple."""
    return re.sub(r"[\s  ]+", " ", texte(h)).strip()


AUJ = _dt.date(2026, 11, 7)
A.aujourdhui = lambda: AUJ                                   # le jour de l'écran, figé (le plan du bouton en dépend)
A.maintenant = lambda: "2026-11-07T10:30"                   # l'heure d'une récupération, figée


# ------------------------------------------------------------------ la mise en forme attendue, écrite ici
JOURS = ("lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim.")


def fr(x, nd=1):
    """Un nombre à la française, arrondi demi vers l'extérieur sur sa valeur décimale (comme l'écran)."""
    return C.fr(x, nd).replace("-", "−")


def taux_txt(t):
    """Le taux tel que la pastille l'écrit (C.chip) : « 87 % », « > 999 % »."""
    return html.unescape(C._taux_txt(C.pct(t))[0])


def survol_verdict(t):
    """L'infobulle du VERDICT pour un taux (``commun.verdict_mot``) : le taux écrit (« 87 % »), ou sa valeur exacte au-delà de 999 %."""
    ecrit, exact = C._taux_txt(C.pct(t))
    return exact.strip() or f'title="{ecrit}"'


def haut(t):
    """Une échéance calculée au dixième de jour SUPÉRIEUR (MATURITE_MOTEUR.md § 3 : jamais annoncée plus tôt que le calcul).
    Le harnais suit (audit du 28/11/2026, PBB-11) : il attendait le dixième le plus proche, « J + 10,7 » pour 10,7286 j."""
    return math.ceil(t * 10 - 1e-9) / 10


def jplus(t):
    return f"J{NB}+{NB}{C.fr(haut(t), 1)}"


def instant(iso, annee=None, mot="vers"):
    d = _dt.datetime.fromisoformat(iso)
    an = "" if annee is None or d.year == annee else f"/{d.year}"
    return f"{JOURS[d.weekday()]}{NB}{d:%d/%m}{an}{NB}{mot}{NB}{d.hour}{NB}h"


# ------------------------------------------------------------------ 1. la note neuve
print("=== 1. La note neuve : « Décoffrage · 21 MPa : J + 10,8 » ===")
r0 = req(module="age", action="nouveau")
m0 = M.calculer(EN.nouvel_element("Coulage 1"))
o0 = m0["objectifs"][0]
v0 = re.search(r'<div class="verdict age-v"[^>]*>.*?</div></div>', r0["resultat"], re.S)
chk("la note neuve se calcule : C30/37, béton à durcissement moyen, 20 °C constante, « Décoffrage » à 70 % de f_ck non daté",
    r0["ok"] and r0["etat"]["coulages"][0]["classe"] == "C30/37" and r0["etat"]["coulages"][0]["durcissement"]["beton"] == "moyen"
    and r0["etat"]["coulages"][0]["objectifs"][0]["age"] is None, r0.get("erreur"))
chk("le verdict se lit d'un coup d'œil : « J + 10,8 » (10,73 j au dixième supérieur, sans « j » redit), « Décoffrage · 21 MPa », la variante prudente du moteur (J + 12,2)",
    v0 and "J +10,8Décoffrage" in texte(v0.group(0)) and "Décoffrage · 21 MPa" in texte(v0.group(0)) and abs(o0["t"] - 10.73) < 0.01
    and f"prudent (−{NB}3{NB}°C) : {jplus(o0['prudent']['t'])}" in texte(v0.group(0)) and abs(o0["prudent"]["t"] - 12.19) < 0.01,
    v0 and texte(v0.group(0)))
d0 = r0["donnees"]
secs = re.findall(r'<div class="sec( open)?" data-sec="(\w+)"( data-secondaire="1")?>', d0)
chk("quatre rubriques : Béton (ouverte), Températures, Objectifs, Hypothèses (secondaire) ; la colonne compacte (data-elements)",
    [(o, k, s) for o, k, s in secs] == [(" open", "bt", ""), ("", "tp", ""), ("", "ob", ""), ("", "hy", ' data-secondaire="1"')]
    and '<div class="et-elsel" data-elements="1">' in d0, secs)
chk("trois vues — Courbe, Températures, Tableau — hors échelle, chacune sous son en-tête",
    [v["cle"] for v in r0["vues"]] == ["courbe", "temperatures", "tableau"] and all(v["echelle"] is False and "et-ent" in v["entete"] for v in r0["vues"]))
chk("la note neuve est une consultation (aucun objectif daté) : le statut le dit, le résumé nomme l'échéance",
    "Consultation" in r0["statut_html"] and r0["resume"]["gouvernant"] == "Coulage 1 · Décoffrage 21 MPa : J + 10,8", r0["resume"])
# J + 6,5 en ciment N (conception § 2.5)
rN = saisir(r0["etat"], "durcissement/choix", "ciment:N")
chk("le ciment N (au lieu du béton moyen) : J + 6,5 — et la ligne discrète dit le r supposé (50 %) et s = 0,25",
    "6,5" in texte(re.search(r'<div class="verdict.*?</div></div>', rN["resultat"], re.S).group(0))
    and f"f<sub>cm</sub>(2{NB}j) = 50{NB}% de f<sub>cm</sub>(28{NB}j) · s = 0,25" in rN["donnees"], texte(rN["resultat"])[:200])

# ------------------------------------------------------------------ 2. l'écran = le moteur
print("\n=== 2. Chaque nombre et chaque date affichés = le moteur ===")
RELEVE = ("2026-11-02;9,5;mesuré\n2026-11-03;8,0;mesuré\n2026-11-04;—;mesuré\n2026-11-05;6,5;mesuré\n2026-11-06;-2,0;mesuré\n"
          "2026-11-07;4,0;mesuré\n2026-11-08;6,0;prévision\n2026-11-09;7,5;prévision\n2026-11-10;8,5;prévision\n2026-11-11;7,0;prolongé")
FROID = "\n".join(["2,0"] * 7 + ["20,0"] * 7)                 # le défaut n° 1 de l'ancien écran : 7 j à 2 °C puis 7 j à 20 °C
CAS = {
    "neuf": coulage(),
    "ciment N, daté le 02/11 à 16 h, décoffrage à J + 3": coulage(durcissement__mode="ciment", date="2026-11-02", heure=16,
                                                                 objectifs=[objectif("Décoffrage", age=3.0)]),
    "relevé de Namur, trois objectifs (dont un modèle en MPa sur la moyenne)": coulage(
        "Voile R+1", date="2026-11-02", heure=7, temperature__mode="releve", temperature__releve=RELEVE, temperature__lieu="Namur",
        objectifs=[objectif("Décoffrage", age=6.0), M.modele_objectif("hors_gel", 30.0), objectif("Mise en charge", mode="mpa", mpa=25.0, base="fck")]),
    "défaut n° 1 : 7 j à 2 °C puis 7 j à 20 °C, ciment N, EC2, 15 MPa caractéristique": coulage(
        durcissement__mode="ciment", loi__mode="ec2", temperature__mode="releve", temperature__releve=FROID,
        objectifs=[objectif("Décoffrage", mode="mpa", mpa=15.0, base="fck")]),
    "non atteignable (40 MPa sur un C30/37) et jamais (−15 °C en loi EC2)": coulage(
        temperature__T=-15.0, loi__mode="ec2", objectifs=[objectif("Trop haut", mode="mpa", mpa=40.0), objectif("Gelé", age=5.0)]),
    "essai cube calé, Arrhenius 45 kJ/mol, C25/30 lent": coulage(
        classe="C25/30", durcissement__beton="lent", loi__mode="perso", loi__Ea_kJ=45.0, temperature__T=12.0, date="2026-12-28", heure=18,
        essai__actif=True, essai__age=7.0, essai__mpa=18.0, essai__caler=True, objectifs=[objectif("Décoffrage", age=10.0), objectif("100 %", pct=100.0)]),
    "r connu 0,40, objectif daté non tenu (C20/25, 5 °C)": coulage(
        classe="C20/25", durcissement__mode="r", durcissement__r=0.40, temperature__T=5.0, objectifs=[objectif("Désétaiement", pct=80.0, age=4.0)]),
    "météo importée (Bruxelles, décoffrage à J + 3)": A._etat_meteo(True)["coulages"][0],
}


def bloc(h, i):
    m = re.search(rf'<section class="et-bloc [^"]*" data-theme="{i}">(.*?)</section>', h, re.S)
    return m.group(1) if m else ""


def lignes_bloc(h, i):
    return re.findall(r'<div class="el vc[^"]*"[^>]*>(.*?)</div></div>', bloc(h, i), re.S)


def controle_ecran(nom, c, ecran=None):
    """Les fautes de l'écran face au moteur pour un coulage : chaque nombre, chaque date."""
    fautes = []
    m = M.calculer(c)
    rep = ecran or calc({"version": 2, "coulages": [c], "actif": 0})
    res, an = rep["resultat"], (int(m["temps"]["date"][:4]) if m["temps"]["date"] else None)
    vb = re.search(r'<div class="verdict[^"]*"[^>]*>.*?</div></div>', res, re.S)
    vb = vb.group(0) if vb else ""
    v = texte(vb)
    o = m["objectifs"][0]
    # le verdict : le premier objectif
    if o["age_prevu"] is not None:
        # (25/12/2026 — le contrôle SUIT : le verdict est un MOT, plus un pourcentage en grand ; le taux du moteur est dans son infobulle, et il se
        #  LIT sur la ligne de l'objectif, dans le bloc « Objectifs »)
        if o["taux"] is not None and (survol_verdict(o["taux"]) not in vb or taux_txt(o["taux"]) not in texte(bloc(res, 0)) or 'class="chip xl' in vb):
            fautes.append(f"{nom} : verdict sans le taux {o['taux']}")
        if f"{fr(o['f_prevu'])}{NB}MPa" not in v or f"{fr(o['f_prevu_prudent'])}{NB}MPa" not in v:
            fautes.append(f"{nom} : verdict sans f(t_prévu) = {o['f_prevu']} ou sa variante prudente")
        if o["instant_prevu"] and instant(o["instant_prevu"], an, "à") not in v:
            fautes.append(f"{nom} : verdict sans la date de l'opération {o['instant_prevu']}")
    elif o["t"] is not None:
        if f"J +{C.fr(haut(o['t']), 1)}{o['nom']}" not in v:
            fautes.append(f"{nom} : verdict sans l'âge {o['t']}")
        if o["instant"] and instant(o["instant"], an) not in v:
            fautes.append(f"{nom} : verdict sans l'instant {o['instant']}")
        if m["synthese"]["prudent_distinct"] and o["prudent"]["t"] != o["t"] and jplus(o["prudent"]["t"]) not in v:
            fautes.append(f"{nom} : verdict sans la variante prudente {o['prudent']['t']}")
    # le bloc « Objectifs » : une ligne par objectif, dans l'ordre
    ls = lignes_bloc(res, 0)
    if len(ls) != len(m["objectifs"]):
        fautes.append(f"{nom} : {len(ls)} lignes d'objectifs pour {len(m['objectifs'])}")
    for x, h in zip(m["objectifs"], ls):
        t = texte(h)
        if not t.startswith(x["nom"]):
            fautes.append(f"{nom} : ligne « {t[:30]} » pour « {x['nom']} »")
        if f"{C.nb(x['cible'], 1)}{NB}MPa" not in t:
            fautes.append(f"{nom}/{x['nom']} : cible {x['cible']} absente")
        if x["age_prevu"] is not None:
            if x["taux"] is not None and taux_txt(x["taux"]) not in t:
                fautes.append(f"{nom}/{x['nom']} : taux {x['taux']} absent")
            if f"{fr(x['f_prevu'])}{NB}MPa" not in t:
                fautes.append(f"{nom}/{x['nom']} : f_prévu {x['f_prevu']} absent")
        elif x["t"] is not None:
            if jplus(x["t"]) not in t:
                fautes.append(f"{nom}/{x['nom']} : âge {x['t']} absent")
            if x["instant"] and instant(x["instant"], an) not in t:
                fautes.append(f"{nom}/{x['nom']} : instant {x['instant']} absent")
            if m["synthese"]["prudent_distinct"] and x["prudent"]["t"] != x["t"] and f"prudent {jplus(x['prudent']['t'])}" not in t:
                fautes.append(f"{nom}/{x['nom']} : prudent {x['prudent']['t']} absent")
        elif x["etat"] == "non_atteignable" and "non atteignable" not in t:
            fautes.append(f"{nom}/{x['nom']} : « non atteignable » absent")
        elif x["etat"] == "jamais" and "jamais" not in t:
            fautes.append(f"{nom}/{x['nom']} : « jamais » absent")
    # le bloc « Températures »
    bt = texte(bloc(res, 1))
    sy = m["synthese"]
    for q in (sy["T_moy"], sy["T_min"], sy["T_max"]):
        if f"{fr(q)}{NB}°C" not in bt:
            fautes.append(f"{nom} : température {q} absente du bloc")
    if f"{fr(sy['t_T_28'])}{NB}j" not in bt:
        fautes.append(f"{nom} : t_T(28 j) = {sy['t_T_28']} absent")
    g = m["gel"]
    if g["t_5MPa"] is not None and jplus(g["t_5MPa"]) not in bt:
        fautes.append(f"{nom} : 5 MPa à {g['t_5MPa']} absent")
    if g["alerte"] != ("protéger" in bt):
        fautes.append(f"{nom} : l'alerte de gel ({g['alerte']}) n'est pas celle du bloc")
    # le bloc « Essai »
    x = m["essai"]
    be = texte(bloc(res, 2))
    if (x is None) != (be == ""):
        fautes.append(f"{nom} : bloc « Essai » présent sans essai, ou l'inverse")
    if x:
        for q in (x["f_cyl"], x["f_prevu"]):
            if f"{fr(q)}{NB}MPa" not in be:
                fautes.append(f"{nom} : essai {q} absent")
        if x["ecart"] is not None and f"{C.fr(abs(x['ecart']), 0)} %" not in be:
            fautes.append(f"{nom} : écart de l'essai {x['ecart']} absent")
        if x["cale"] and f"s = {C.nb(x['s_cale'], 3)}" not in be:
            fautes.append(f"{nom} : s calé absent")
    # les avertissements : chacun écrit
    tr = plat(res)
    for a in m["avertissements"]:
        if plat(C.symb_math(a["message"])) not in tr:
            fautes.append(f"{nom} : avertissement « {a['code']} » absent")
    # le tableau jour par jour
    tab = next(vv["svg"] for vv in rep["vues"] if vv["cle"] == "tableau")
    rows = re.findall(r"<tr[^>]*><th>(\d+)</th>(.*?)</tr>", tab, re.S)
    if len(rows) != len(m["tableau"]["lignes"]):
        fautes.append(f"{nom} : {len(rows)} lignes au tableau pour {len(m['tableau']['lignes'])}")
    for (j, h), li in zip(rows, m["tableau"]["lignes"]):
        cases = [texte(x) for x in re.findall(r"<td[^>]*>(.*?)</td>", h)]
        att = ([_dt.date.fromisoformat(li["date"]).strftime("%d/%m/%Y")] if m["temps"]["date"] else [])
        att += [fr(li["T"]) if li["T"] is not None else "—", A.MOTS_SOURCE[li["source"]]]
        if m["tableau"]["horaire"]:
            att += [fr(li["T_min_h"]) if li["T_min_h"] is not None else "—", fr(li["T_max_h"]) if li["T_max_h"] is not None else "—"]
        att += [C.fr(li["k"], 3), C.fr(li["t_T"], 2), C.fr(li["beta"], 3), C.fr(li["fcm"], 1), C.fr(li["fck"], 1)]
        if int(j) != li["jour"] or cases != att:
            fautes.append(f"{nom} : jour {j} du tableau {cases} ≠ {att}")
            break
    # (25/12/2026, charte E27) au pied : « Estimation » reste LUE sous les blocs — elle change l'usage du résultat : confirmer avant
    # une opération critique — ; la méthode (la loi, le durcissement et leurs sources, la température saisie) et ce qui n'est pas
    # couvert sont REPLIÉS sous une ligne qui les compte, et nulle part ailleurs. (Rien ne lisait ces phrases avant ce contrôle.)
    repli = REPLI.search(res)
    dehors, lus = REPLI.sub("", res), (AIDE.findall(repli.group(3)) if repli else [])
    if not re.search(r'<div class="et-hyps"><div class="hint"><b>Estimation</b> : avant une opération critique \(désétaiement, mise en charge, '
                     r"précontrainte\), confirmer la résistance par des éprouvettes conservées sur chantier ou une maturométrie étalonnée, et valider "
                     r"le délai avec le bureau d'études\.</div></div>", dehors):
        fautes.append(f"{nom} : « Estimation » (confirmer avant une opération critique) n'est plus lue sous les blocs")
    if (not repli or repli.group(1) != "Hypothèses et limites" or repli.group(2) != "2" or len(lus) != 2
            or not lus[0].startswith("<b>Méthode</b> : ") or "à la température saisie (celle de l'air à défaut de celle du béton)" not in lus[0]
            or C.esc(m["materiau"]["durcissement"]["libelle"]) not in lus[0] or C.esc(m["materiau"]["durcissement"]["source"]) not in lus[0]
            or C.esc(m["materiau"]["loi"]["source"]) not in lus[0]
            # (réunion de l'étape 5, 26/12/2026) « Non couvert » est une LISTE, un point par ligne (commun.points) : les mêmes mots
            or lus[1] != C.points("<b>Non couvert</b>", m["non_couvert"], C.symb_math) or any(C.symb_math(x) not in lus[1] for x in m["non_couvert"])
            or (len(m["non_couvert"]) > 1 and lus[1].count("<li>") != len(m["non_couvert"]))
            or "<b>Méthode</b>" in dehors or "<b>Non couvert</b>" in dehors or not res[repli.end():].startswith("</div>")):
        fautes.append(f"{nom} : la méthode et ce qui n'est pas couvert ne sont pas repliés sous UNE ligne (2), à la fin du corps")
    # la courbe : chaque objectif atteint dans l'horizon porte son étiquette
    svg = next(vv["svg"] for vv in rep["vues"] if vv["cle"] == "courbe")
    for x in m["courbes"]["objectifs"]:
        if x["t"] is not None and x["t"] <= m["courbes"]["horizon"] and f"J+{C.fr(haut(x['t']), 1)}" not in html.unescape(svg):
            fautes.append(f"{nom} : la courbe n'étiquette pas « {x['nom']} » à J+{x['t']}")
    return fautes


ECRANS = {}
for nom_cas, c in CAS.items():
    ECRANS[nom_cas] = calc({"version": 2, "coulages": [c], "actif": 0})
    f = controle_ecran(nom_cas, c, ECRANS[nom_cas])
    chk(f"écran = moteur — {nom_cas}", not f, f[:4])

# des valeurs attendues, en clair
m_d1 = M.calculer(CAS["défaut n° 1 : 7 j à 2 °C puis 7 j à 20 °C, ciment N, EC2, 15 MPa caractéristique"])
chk("le défaut n° 1 de l'ancien écran : atteint dans le 8ᵉ jour civil (J + 6,9 : le jour 7 commence à J + 6,5), plus « 4,8 j »",
    6.5 < m_d1["objectifs"][0]["t"] < 7.5 and "4,8" not in texte(ECRANS["défaut n° 1 : 7 j à 2 °C puis 7 j à 20 °C, ciment N, EC2, 15 MPa caractéristique"]["resultat"]),
    m_d1["objectifs"][0]["t"])
e_rel = ECRANS["relevé de Namur, trois objectifs (dont un modèle en MPa sur la moyenne)"]
chk("un relevé avec un jour à −2 °C le 5ᵉ jour : l'avertissement de gel (s'il précède 5 MPa) ou « hors gel », comme le moteur ; la ligne "
    "« sans donnée » du 04/11 est dite", "1 jour sans température" in texte(e_rel["resultat"]), texte(e_rel["resultat"])[-800:])
m_md = M.calculer(CAS["météo importée (Bruxelles, décoffrage à J + 3)"])
chk("météo importée, décoffrage à J + 3 : le verdict porte la date de l'opération « ven. 30/10 à 15 h » et le taux du moteur",
    instant(m_md["objectifs"][0]["instant_prevu"], 2026, "à") == f"ven.{NB}30/10{NB}à{NB}15{NB}h"
    and taux_txt(m_md["objectifs"][0]["taux"]) in texte(ECRANS["météo importée (Bruxelles, décoffrage à J + 3)"]["resultat"]))
r_an = ECRANS["essai cube calé, Arrhenius 45 kJ/mol, C25/30 lent"]
m_an = M.calculer(CAS["essai cube calé, Arrhenius 45 kJ/mol, C25/30 lent"])
chk("une échéance de l'année suivante (bétonnage le 28/12/2026) s'écrit avec son année (« …/2027 »)",
    m_an["objectifs"][1]["instant"][:4] == "2027" and "/2027" in texte(r_an["resultat"]), m_an["objectifs"][1]["instant"])
chk("la courbe calée sur l'essai : s calé du moteur, l'avis « Courbe CALÉE » et « (calé) » dans le bloc",
    m_an["materiau"]["cale"] and f"s = {C.nb(m_an['materiau']['s'], 3)} (calé)" in texte(r_an["resultat"]) and "Courbe CALÉE" in texte(r_an["resultat"]))

# ------------------------------------------------------------------ 3. les fenêtres de calcul, réévaluées
print("\n=== 3. Les fenêtres de calcul : chaque ligne réévaluée ===")
FX = re.compile(r'<div class="fx">(.*?)</div>', re.S)
SPAN = re.compile(r'<span(?: class="([^"]*)")?>(.*?)</span>', re.S)


def evaluer(vals):
    """« exp(0,4391 × (1 − √(28 / 3))) » → le nombre (exp, ln, √, max(a ; b), ², les parenthèses)."""
    s = html.unescape(re.sub(r"<[^>]+>", "", vals))
    s = s.replace(NB, "").replace(C.FINE, "").replace(" ", "").replace("−", "-")
    s = re.sub(r"(\d),(\d)", r"\1.\2", s).replace(";", ",")
    s = re.sub(r"√(\d+(?:\.\d+)?)", r"sqrt(\1)", s).replace("√(", "sqrt(")
    s = s.replace("×", "*").replace("²", "**2").replace("ln(", "log(")
    return eval(s, {"__builtins__": {}}, {"sqrt": math.sqrt, "exp": math.exp, "log": math.log, "max": max})  # noqa: S307


def lire_res(t):
    t = texte(t).replace(NB, " ").replace(C.FINE, "")
    mt = re.match(r"([-−]?\d+(?:,(\d+))?)", t)
    x = float(mt.group(1).replace("−", "-").replace(",", "."))
    return x, len(mt.group(2) or ""), "%" in t


def controle_formules(rep, nom):
    fautes, n, lues = [], 0, 0
    for ligne in FX.findall(rep["volets"]):
        spans = SPAN.findall(ligne)
        parts = [t for cls, t in spans if cls in ("s", "")]
        res = next((t for cls, t in spans if cls == "r" or cls.startswith("chip")), None)
        if res is None or len(parts) not in (2, 3):
            fautes.append(f"{nom} : ligne mal formée « {texte(ligne)[:60]} »")
            continue
        if len(parts) == 2:
            lues += 1
            continue
        n += 1
        try:
            val = evaluer(parts[2])
        except Exception as e:  # noqa: BLE001 — une expression illisible est une faute
            fautes.append(f"{nom} {texte(parts[0])} : illisible ({e}) : {texte(parts[2])}")
            continue
        if texte(res).startswith(">"):                      # au-delà du plafond de la pastille : « > 999 % »
            if not val * 100.0 > C.PLAFOND_TAUX:
                fautes.append(f"{nom} {texte(parts[0])} = {val} écrit « {texte(res)} »")
            continue
        att, nd, pct = lire_res(res)
        if pct and texte(parts[0]) == "η":
            val *= 100.0
        tol = 0.5 * 10 ** -nd + 2e-3 * abs(att) + (0.5 if pct else 0)
        if abs(val - att) > tol:
            fautes.append(f"{nom} {texte(parts[0])} = {texte(parts[2])} → {val} ≠ {att}")
    return fautes, n, lues


total = 0
for nom_cas, rep in ECRANS.items():
    f, n, lues = controle_formules(rep, nom_cas)
    total += n
    chk(f"fenêtres : chaque ligne réévaluée ({n}, et {lues} valeurs posées par la loi) — {nom_cas}", not f and n >= 8, f[:3])
cles_vues = {f["cle"] for nom_cas, c in CAS.items() for x in [M.calculer(c)]
             for f in x["materiau"]["formules"] + x["gel"]["formules"] + [x["temperature"]["formule_k"]]
             + [g for o in x["objectifs"] for g in o["formules"]] + (x["essai"]["formules"] if x["essai"] else [])}
chk(f"chaque formule du moteur a son gabarit ou son texte (moteur.EXPRESSIONS, moteur.LUES) — {len(cles_vues)} sortes vues ici, {total} lignes réévaluées",
    all(k in M.EXPRESSIONS or k in M.LUES for k in cles_vues) and len(cles_vues) >= 18 and total > 120, sorted(cles_vues - set(M.EXPRESSIONS) - set(M.LUES)))
ids = set(re.findall(r'id="ck-([^"]+)"', ECRANS["essai cube calé, Arrhenius 45 kJ/mol, C25/30 lent"]["volets"]))
annonces = {x for nom_cas, rep in ECRANS.items() for x in re.findall(r'data-calcul="([^"]+)"', rep["resultat"])}
chk("chaque ligne qui annonce un calcul a sa fenêtre (o0, o1, s0, s1, gel, s2)",
    {"o0", "o1", "s0", "s1", "gel", "s2"} <= ids and all(any(f'id="ck-{a}"' in rep["volets"] for rep in ECRANS.values()) for a in annonces), (ids, annonces))

# ------------------------------------------------------------------ 4. les saisies
print("\n=== 4. Les saisies : chaque champ relié, les refus, les effets de bord ===")
e0 = r0["etat"]
RELIES = [("classe", "C35/45", lambda c: c["classe"] == "C35/45"),
          ("durcissement/choix", "beton:rapide", lambda c: c["durcissement"]["mode"] == "beton" and c["durcissement"]["beton"] == "rapide"),
          ("durcissement/choix", "ciment:S", lambda c: c["durcissement"]["mode"] == "ciment" and c["durcissement"]["ciment"] == "S"),
          ("durcissement/choix", "r", lambda c: c["durcissement"]["mode"] == "r"),
          ("date", "02/11/2026", lambda c: c["date"] == "2026-11-02"), ("date", "", lambda c: c["date"] is None),
          ("heure", "7", lambda c: c["heure"] == 7), ("temperature/T", "-5", lambda c: c["temperature"]["T"] == -5.0),
          ("temperature/mode", "releve", lambda c: c["temperature"]["mode"] == "releve"), ("marge", "4,5", lambda c: c["marge"] == 4.5),
          ("loi/mode", "perso", lambda c: c["loi"]["mode"] == "perso"), ("loi/Ea_kJ", "45", lambda c: c["loi"]["Ea_kJ"] == 45.0),
          ("essai/actif", True, lambda c: c["essai"]["actif"] is True), ("essai/age", "3,5", lambda c: c["essai"]["age"] == 3.5),
          ("essai/mpa", "21,6", lambda c: c["essai"]["mpa"] == 21.6), ("essai/eprouvette", "cylindre", lambda c: c["essai"]["eprouvette"] == "cylindre"),
          ("essai/caler", True, lambda c: c["essai"]["caler"] is True), ("nom", "Voile R+1", lambda c: c["nom"] == "Voile R+1"),
          ("objectifs/0/nom", "Désétaiement", lambda c: c["objectifs"][0]["nom"] == "Désétaiement"),
          ("objectifs/0/pct", "50", lambda c: c["objectifs"][0]["pct"] == 50.0), ("objectifs/0/age", "3", lambda c: c["objectifs"][0]["age"] == 3.0),
          ("objectifs/0/mode", "mpa", lambda c: c["objectifs"][0]["mode"] == "mpa" and c["objectifs"][0]["mpa"] == 21.0),
          ("objectifs/+", "nouveau", lambda c: [o["nom"] for o in c["objectifs"]] == ["Décoffrage", "Objectif 2"] and c["objectifs"][1]["pct"] == 70.0),
          ("objectifs/+", "reprise", lambda c: c["objectifs"][1]["mpa"] == 10.0 and c["objectifs"][1]["base"] == "fcm"),
          ("durcissement/r", "0,4", lambda c: c["durcissement"]["r"] == 0.4)]
mal = []
for ch, v, cond in RELIES:
    out = saisir(e0, ch, v)
    if out["message"] or not cond(out["etat"]["coulages"][0]):
        mal.append((ch, v, out["message"]))
chk(f"{len(RELIES)} saisies reliées à l'état (nombres à la française, segments, cases, menus, objectifs, modèles) sans message", not mal, mal)
e2 = saisir(saisir(e0, "objectifs/+", "hors_gel")["etat"], "objectifs/0/age", "3")["etat"]
chk("un objectif en MPa est fixe, un objectif en % suit la classe (C30/37 → C40/50 : 21 → 28 MPa)",
    M.calculer(saisir(e2, "classe", "C40/50")["etat"]["coulages"][0])["objectifs"][0]["cible"] == 28.0
    and M.calculer(saisir(e2, "classe", "C40/50")["etat"]["coulages"][0])["objectifs"][1]["cible"] == 5.0)
e_mpa = saisir(saisir(e0, "objectifs/0/mode", "mpa")["etat"], "objectifs/0/mpa", "18")["etat"]
chk("de la cible en MPa à la cible en % : 18 MPa du C30/37 → 60 % ; en %, la base est forcée à la caractéristique",
    saisir(e_mpa, "objectifs/0/mode", "pct")["etat"]["coulages"][0]["objectifs"][0]["pct"] == 60.0
    and saisir(saisir(e_mpa, "objectifs/0/base", "fcm")["etat"], "objectifs/0/mode", "pct")["etat"]["coulages"][0]["objectifs"][0]["base"] == "fck")
ret = saisir(e2, "objectifs/0/-", "1")
chk("retirer un objectif : le second devient le premier (le verdict le suit)", [o["nom"] for o in ret["etat"]["coulages"][0]["objectifs"]] == ["Hors gel"]
    and "Hors gel · 5 MPa" in texte(ret["resultat"]))
REFUS = [("temperature/T", "-25", "Température : −25 est sous le minimum −20 (°C)"), ("marge", "11", "Marge sur les prévisions"),
         ("loi/Ea_kJ", "70", "Énergie d'activation"), ("durcissement/r", "0,1", "Rapport r"), ("objectifs/0/pct", "4", "Objectif 1, cible"),
         ("objectifs/0/age", "400", "Objectif 1, âge prévu"), ("objectifs/0/age", "trois", "Objectif 1, âge prévu"),
         ("essai/mpa", "200", "Résistance mesurée"), ("essai/age", "0", "Âge de l'essai"), ("heure", "25", "Heure de fin du bétonnage"),
         ("heure", "7,5", "heure entière"), ("date", "32/13/2026", "date illisible"), ("temperature/T", "douze", "nombre illisible"),
         ("nom", "x" * 81, "Nom trop long"), ("objectifs/0/nom", "y" * 41, "Objectif 1, nom"), ("objectifs/0/-", "1", "au moins un objectif"),
         ("objectifs/+", "inconnu", "modèle d'objectif inconnu"), ("objectifs/7/nom", "x", "objectif inconnu"), ("classe", "C99/99", "Classe"),
         ("durcissement/choix", "beton:tres_lent", "Durcissement"), ("inconnu", "1", "champ inconnu"), ("essai/actif", "peut-être", "case à cocher")]
mal = []
for ch, v, mot in REFUS:
    out = req(module="age", action="modifier", etat=copy.deepcopy(e0), chemin=ch.split("/"), valeur=v)
    if not out.get("ok") or not out.get("message") or mot.lower() not in out["message"].lower() or out["etat"] != e0:
        mal.append((ch, v, out.get("message") or out.get("erreur")))
chk(f"{len(REFUS)} saisies refusées : un message qui nomme le champ, l'état intact, jamais une exception", not mal, mal)
e8 = e0
for k in range(7):
    e8 = saisir(e8, "objectifs/+", "nouveau")["etat"]
o9 = req(module="age", action="modifier", etat=copy.deepcopy(e8), chemin=["objectifs", "+"], valeur="nouveau")
chk("huit objectifs au plus : le neuvième est refusé, et la rubrique ne propose plus d'en ajouter",
    len(e8["coulages"][0]["objectifs"]) == 8 and "au plus 8" in (o9["message"] or "") and o9["etat"] == e8 and 'data-chemin="objectifs/+"' not in o9["donnees"])
r_rel = saisir(saisir(e0, "temperature/mode", "releve")["etat"], "temperature/releve", "12\nabc\n13")
chk("un relevé illisible reste à l'écran avec son erreur et sa ligne ; le calcul garde le précédent",
    "Relevé refusé" in r_rel["message"] and "abc" in r_rel["donnees"] and r_rel["etat"]["coulages"][0]["temperature"]["releve"] == ""
    and r_rel["etat"]["coulages"][0][A.BROUILLON]["texte"] == "12\nabc\n13")
r_f = saisir(e0, "temperature/fichier", {"nom": "releve.csv", "texte": RELEVE})
chk("un fichier lu devient le relevé (mode « Relevé », son nom écrit)", r_f["message"] is None
    and r_f["etat"]["coulages"][0]["temperature"]["mode"] == "releve" and "releve.csv" in r_f["donnees"])
chk("le champ r n'apparaît qu'en « r connu » ; E_a qu'en « Eₐ saisie » ; l'essai qu'une fois coché",
    'data-chemin="durcissement/r"' not in r0["donnees"] and 'data-chemin="durcissement/r"' in saisir(e0, "durcissement/choix", "r")["donnees"]
    and 'data-chemin="loi/Ea_kJ"' not in r0["donnees"] and 'data-chemin="loi/Ea_kJ"' in saisir(e0, "loi/mode", "perso")["donnees"]
    and 'data-chemin="essai/mpa"' not in r0["donnees"] and 'data-chemin="essai/mpa"' in saisir(e0, "essai/actif", True)["donnees"])
chk("le menu « Durcissement » a deux groupes : le bon de livraison (rapide, moyen, lent, r connu) puis le ciment (R, N, S)",
    re.findall(r'<optgroup label="([^"]+)">', r0["donnees"]) == ["Bon de livraison · NBN EN 206", "Ciment · EN 1992-1-1"]
    and re.findall(r'<option value="(beton:\w+|r|ciment:\w)"', r0["donnees"]) == ["beton:rapide", "beton:moyen", "beton:lent", "r", "ciment:R", "ciment:N", "ciment:S"])
chk("les six modèles d'objectif, chacun avec sa source au survol",
    all(f'data-valeur="{k}" title="{C.esc(src)}"' in r0["donnees"] for k, *_x, src in M.MODELES_OBJECTIF))
# L'aide de la loi k(T) ne dit que ce qui est VRAI (relecture du 11/11/2026) : la loi belge est plus prudente que (B.10)
# par temps froid, PAS « la plus prudente » — sous 0 °C elle compte encore un peu là où (B.10) compte 0, et une E_a haute
# (ciments au laitier) donne moins qu'elle. Recalculé ici : à 5 °C, 0,45 (belge) contre 0,479 (B.10) et 0,369 (45 kJ/mol).
aide_loi = html.unescape(A._aide_loi())
k5 = {"nbn": L.k_nbn(5.0), "ec2": L.k_ec2(5.0), "e45": L.k_arrhenius(5.0, 45.0)}
chk("l'aide de la loi k(T) est exacte : « plus prudente que (B.10) » (0,45 < 0,479 à 5 °C), jamais « la plus prudente » (0,369 pour 45 kJ/mol) ; "
    "elle dit que la loi belge compte encore sous 0 °C (0,3 à 0 °C), où le tableau de la norme s'arrête (−5 °C) et jusqu'où il est "
    "prolongé (−10 °C), et qu'une E_a haute rend le tableau belge optimiste — ses nombres sont ceux des tables du moteur",
    abs(k5["nbn"] - 0.45) < 1e-12 and abs(k5["ec2"] - 0.4787) < 5e-5 and abs(k5["e45"] - 0.3691) < 5e-5 and k5["e45"] < k5["nbn"] < k5["ec2"]
    and L.k_nbn(-3.0) > 0.0 == L.k_ec2(-3.0)
    and "plus prudente que (B.10) par temps froid" in aide_loi and "la plus prudente" not in aide_loi
    and abs(L.k_nbn(0.0) - 0.30) < 1e-12 and L.K_NBN_NORME[0][0] == -5.0 and L.T_NUL_NBN == -10.0 and (L.EA_MIN, L.EA_MAX) == (20.0, 60.0)
    and "(0,3 à 0 °C ; le tableau de la norme s'arrête à −5 °C, prolongé ici jusqu'à 0 à −10 °C)" in aide_loi
    and "le tableau belge peut alors être optimiste" in aide_loi and "(20 à 60 kJ/mol)" in aide_loi, aide_loi[-520:])

# La relecture des captures du 11/11/2026 — six points de finition, chacun figé ici.
e_cap = note(coulage("Voile", temperature__mode="releve", temperature__releve=RELEVE, objectifs=[objectif("Décoffrage"), objectif("Daté", age=6.0)]))
r_cap, r_capd = calc(e_cap), calc(note(coulage("Voile", date="2026-11-02", temperature__mode="releve", temperature__releve=RELEVE)))
m_cap = M.calculer(e_cap["coulages"][0])
def titres(rep):
    """Les cinq titres du tableau de chaque fenêtre de calcul : {identifiant: [titres]} (texte, sans balises)."""
    out = {}
    for bloc in re.split(r'(?=<[^>]*\bid="ck-)', rep["volets"]):
        ident, tete = re.search(r'\bid="ck-([^"]+)"', bloc), re.search(r"<thead><tr>(.*?)</tr></thead>", bloc, re.S)
        if ident and tete:
            out[ident.group(1)] = [texte(t) for t in re.findall(r"<th[^>]*>(.*?)</th>", tete.group(1), re.S)]
    return out


T_OBJ = ["Objectif", "Comparée à", "Âge équivalent requis", "Atteint", "Résultat"]
t0, t_cap = titres(r0), titres(r_cap)
chk("fenêtres : aucune colonne « Taux » sur ce qui n'en est pas un — les objectifs finissent par « Résultat » (l'ÉCHÉANCE « J + … » d'un objectif "
    "non daté, le TAUX d'un objectif daté), le gel par « Verdict » (« hors gel », « protéger ») entre « 5 MPa atteints » et « Premier jour de gel »",
    set(t0) == {"o0", "s0", "s1", "gel"} and set(t_cap) == {"o0", "o1", "s0", "s1", "gel"}
    and all(t[k] == T_OBJ for t in (t0, t_cap) for k in t if k == "s0" or k.startswith("o"))
    and all(t["gel"] == ["Vérification", "Condition", "5 MPa atteints", "Premier jour de gel", "Verdict"] for t in (t0, t_cap))
    and not any("Taux" in x or "Valeur" in x or "Limite" in x for t in (t0, t_cap) for v in t.values() for x in v)
    and m_cap["objectifs"][0]["age_prevu"] is None and m_cap["objectifs"][1]["taux"] is not None
    and f">J + {C.fr(m_cap['objectifs'][0]['t'], 1)}<" in r_cap["volets"] and taux_txt(m_cap["objectifs"][1]["taux"]) in texte(r_cap["volets"]),
    (t0, t_cap))
chk("fenêtres : la variante prudente s'écrit en indice — T_prud, k_prud, t_prud —, plus aucun « k,p » ni « t,p » ; t_p reste l'âge prévu",
    all(f"{x}<sub>prud</sub>" in r0["volets"] for x in "Tkt") and not re.search(r"\b[kt],p\b", texte(r0["volets"]) + texte(r_cap["volets"]))
    and "(t<sub>p</sub>)" in r_cap["volets"] and "<sub>prud</sub>" in r_cap["volets"])
chk("vues : la légende de chaque vue est du TEXTE lisible — aucun symbole écrit avec son tiret bas (« f_cm(t) », « t_T ») —, et l'en-tête non plus",
    all(not re.search(r"[A-Za-zα-ω]_[A-Za-z]", v["legende"] + " " + texte(v["entete"])) for rep in (r0, r_cap, r_capd) for v in rep["vues"])
    and "valeurs indicatives (grisé)" in r0["vues"][0]["legende"] and f"avant {C.nb(L.SEUIL_INDICATIF_J, 0)} j équivalents" in r0["vues"][0]["legende"])
tab_cap, tab_0 = r_cap["vues"][2]["svg"], r0["vues"][2]["svg"]
j_gel = [li["jour"] for li in m_cap["tableau"]["lignes"] if li["gel"]]
chk("tableau : sa légende dit ce que l'œil voit — la LIGNE surlignée est le jour où le premier objectif est atteint, le NUMÉRO en bleu un jour de "
    "gel (le 06/11 à −2,0 °C : jour 4), et elle ne parle du gel que s'il y en a",
    j_gel == [4] and re.search(r'<tr class="[^"]*\bgel\b[^"]*"><th>4</th>', tab_cap) and len(re.findall(r'<tr class="[^"]*\bgel\b', tab_cap)) == 1
    and "ligne surlignée : le jour où le premier objectif est atteint" in tab_cap and "numéro du jour en bleu : jour de gel" in tab_cap
    and "moyenne du jour à 0 °C ou moins" in tab_cap and "en bleu, le jour où" not in tab_cap + tab_0
    and "ligne surlignée" in tab_0 and "jour de gel" not in tab_0 and len(re.findall(r'<tr class="[^"]*\bon\b', tab_cap)) == 1, j_gel)
tp_cap = m_cap["temperature"]
chk("résultats : « Jours » compte les jours par source sans phrase coupée, et ce que le calcul suppose APRÈS le dernier jour connu a sa ligne — "
    "« Jours suivants · 6,6 °C · la moyenne des 5 derniers jours connus · k = 0,50 » (le moteur) ; rien de tel à température constante",
    abs(tp_cap["T_fin"] - (4.0 + 6.0 + 7.5 + 8.5 + 7.0) / 5.0) < 1e-12 and abs(tp_cap["k_fin"] - (0.45 + 0.15 * 1.6 / 5.0)) < 1e-12
    and f"5{NB}j mesurés · 3{NB}prévus · 1{NB}prolongé · 1{NB}sans donnée" in texte(r_cap["resultat"])
    and re.search(r"Jours suivants.{0,400}?" + re.escape(f"6,6{NB}°C") + r".{0,400}?" + re.escape(f"la moyenne des 5 derniers jours connus · k{NB}={NB}0,50"),
                  texte(r_cap["resultat"]), re.S)
    and "au-delà :" not in texte(r_cap["resultat"]) and "Jours suivants" not in texte(r0["resultat"]) and "température constante" in texte(r0["resultat"]),
    texte(r_cap["resultat"])[:400])
champ = r'<input data-chemin="date" data-sorte="texte" value="{}" placeholder="{}">'
chk("données : une date de fin du bétonnage LUE SUR LE RELEVÉ se voit dans le champ vide (en grisé) et se dit dessous ; saisie, ou sans relevé daté, "
    "le champ reprend son gabarit « JJ/MM/AAAA » et la phrase disparaît",
    m_cap["temps"]["date_origine"] == "releve" and m_cap["temps"]["date"] == "2026-11-02"
    and champ.format("", "02/11/2026") in r_cap["donnees"] and "Date lue sur la première ligne du relevé (02/11/2026)" in r_cap["donnees"]
    and champ.format("02/11/2026", "JJ/MM/AAAA") in r_capd["donnees"] and "Date lue sur" not in r_capd["donnees"]
    and champ.format("", "JJ/MM/AAAA") in r0["donnees"] and "Date lue sur" not in r0["donnees"])


def ligne_gel(rep):
    """Le texte de la seconde ligne de « Gel avant 5 MPa » (ce que l'ingénieur lit sous le titre) et sa pastille."""
    m_ = re.search(r'<b>Gel avant 5 MPa</b>.*?<span class="et-mot (\w)">([^<]*)</span></div><div class="l2"><span class="cmp">(.*?)</span>', rep["resultat"], re.S)
    return (texte(m_.group(3)), m_.group(2), m_.group(1)) if m_ else ("", "", "")


# « Gel avant 5 MPa » dit QUAND vient le premier gel et SUR QUOI il est jugé — la minimale horaire, sinon la moyenne du jour
# (une nuit peut geler sous une moyenne positive) —, en UNE ligne qui n'est jamais coupée ; la variante prudente se lit dans
# la pastille et dans l'avertissement du moteur.
g0, g_cap, g_capd = ligne_gel(r0), ligne_gel(r_cap), ligne_gel(r_capd)
g_doux = ligne_gel(calc(note(coulage(temperature__mode="releve", temperature__releve="\n".join(["15,0"] * 8)))))
g_sans = ligne_gel(calc(note(coulage(temperature__mode="releve", temperature__releve="9,5\n8,0\n6,5\n-2,0\n4,0"))))
e_prud = note(coulage(heure=0, temperature__mode="releve",
                      temperature__releve="4,0;mesuré\n2,0;prévision\n2,0;prévision\n8,0;prévision\n8,0;prévision"))
r_prud, m_prud = calc(e_prud), M.calculer(e_prud["coulages"][0])
g_prud = ligne_gel(r_prud)
chk("« Gel avant 5 MPa » : à température constante « aucun jour de gel » ; sur un relevé, le premier gel a sa DATE (« gel le 06/11 », ou "
    "« gel au jour 3 » sans date) et la base du jugement est dite (« moyenne du jour ») — y compris quand il n'y a aucun gel",
    g0 == (f"5{NB}MPa (fcm) à J{NB}+{NB}0,9 · aucun jour de gel", "hors gel", "p")
    and g_doux[0].endswith(" · aucun gel (moyenne du jour)") and g_doux[1] == "hors gel"
    and g_cap[0].endswith(" · gel le 06/11 (moyenne du jour)") and g_capd[0].endswith(" · gel le 06/11 (moyenne du jour)")
    and g_sans[0].endswith(" · gel au jour 3 (moyenne du jour)")
    and all("gel ensuite" not in g[0] and "variante prudente" not in g[0] for g in (g0, g_doux, g_cap, g_capd, g_sans, g_prud)),
    (g0, g_doux, g_cap, g_sans))
chk("« Gel avant 5 MPa » · variante prudente seule en alerte (un jour prévu à 2 °C, donc −1 °C en prudent, avant les 5 MPa) : la pastille dit "
    "« à surveiller », la ligne reste courte, et l'avertissement du moteur le dit en clair juste dessous",
    not m_prud["gel"]["alerte"] and m_prud["gel"]["prudent"]["alerte"] and m_prud["gel"]["premier_jour"] is None
    and g_prud == (f"5{NB}MPa (fcm) à {A._jplus(m_prud['gel']['t_5MPa'])} · aucun gel (moyenne du jour)".replace("&nbsp;", NB), "à surveiller", "f")
    and "gel_prudent" in [a["code"] for a in m_prud["avertissements"]] and "Gel possible avant 5 MPa" in texte(r_prud["resultat"]),
    (g_prud, m_prud["gel"]["prudent"]))
# La SECONDE LIGNE d'un résultat ne se replie pas (css/etabli.css : .el.vc .l2 .cmp, une ligne, « … » au-delà). Sa place,
# MESURÉE au navigateur le 11/11/2026 : 313 px au PC et au petit portable (le plus étroit des six formats ; 317 à 340 px
# ailleurs), soit 59 caractères de cette police — « 10 j mesurés · 16 j de prévision · 12 j prolongés · 1 j sans donnée »
# (67) et « mesuré 17,8 MPa (cube 22,0 MPa × 0,811) pour 20,3 MPa prévus (f_cm) » (66) y étaient coupés. La longueur est
# la COPIE nommée de cette mesure (deux langages : la largeur ne se lit pas ici) ; elle se contrôle sur tous les écrans de
# ce test et sur les cas les plus longs.
CMP_MAX = 58


def secondes_lignes(rep):
    return [(texte(a), texte(b)) for a, b in re.findall(r'<div class="l1"><b>(.*?)</b>.*?<div class="l2"><span class="cmp">(.*?)</span>', rep["resultat"], re.S)]


REL_LONG = "\n".join(["2026-11-02;9,5;mesuré"] + [f"2026-11-{d:02d};{t};mesuré" for d, t in zip(range(3, 13), ["8,0", "—", "6,5", "-2,0", "4,0", "3,0", "2,0", "5,0", "6,0", "7,0"])]
                     + [f"2026-11-{d:02d};6,0;prévision" for d in range(13, 29)] + ["2026-11-29;6,0;prolongé", "2026-11-30;6,0;prolongé"]
                     + [f"2026-12-{d:02d};6,0;prolongé" for d in range(1, 11)])
LONGS = {
    "quatre sources à deux chiffres, trois objectifs": calc(note(coulage(
        "Voile", date="2026-11-02", heure=7, temperature__mode="releve", temperature__releve=REL_LONG,
        objectifs=[objectif("Décoffrage des voiles du R+1", age=6.0), M.modele_objectif("hors_gel", 30.0),
                   objectif("Mise en charge", mode="mpa", mpa=25.0, base="fck", age=35.0)]))),
    "essai sur cube, calé": calc(note(coulage(temperature__T=12.0, essai={"actif": True, "age": 7.0, "mpa": 22.0, "eprouvette": "cube", "caler": True}))),
    "gel en alerte, daté": calc(note(coulage(date="2026-12-28", heure=18, temperature__mode="releve", temperature__releve="1,0\n-3,0\n-4,0\n0,0\n2,0\n4,0"))),
}
toutes = [(nom, t, c) for nom, rep in list(ECRANS.items()) + list(LONGS.items()) + [("prudent seul", r_prud), ("relevé daté", r_capd)]
          for t, c in secondes_lignes(rep)]
trop = [(len(c), nom, t, c) for nom, t, c in toutes if len(c) > CMP_MAX]
j_long = [c for t, c in secondes_lignes(LONGS["quatre sources à deux chiffres, trois objectifs"]) if t == "Jours"]
e_long = [c for t, c in secondes_lignes(LONGS["essai sur cube, calé"]) if t.startswith("Essai")]
chk(f"aucune seconde ligne de résultat ne dépasse {CMP_MAX} caractères ({len(toutes)} lignes, {len(ECRANS) + len(LONGS) + 2} écrans) : elle se lirait coupée — "
    "« Jours » compte « 10 j mesurés · 16 prévus · 12 prolongés · 1 sans donnée », l'essai sur cube « mesuré … (cube 22,0 × 0,811) pour … prévus »",
    not trop and len(toutes) > 40
    and j_long == [f"10{NB}j mesurés · 16{NB}prévus · 12{NB}prolongés · 1{NB}sans donnée"]
    and len(e_long) == 1 and re.fullmatch(rf"mesuré 17,8{NB}MPa \(cube 22,0 × 0,811\) pour \d+,\d{NB}MPa prévus", e_long[0]),
    (sorted(trop, reverse=True)[:3], j_long, e_long))

# ------------------------------------------------------------------ 5. le sélecteur de classe
print("\n=== 5. Le sélecteur de classe ===")
sel0 = req(module="age", action="selecteur", etat=e0, role="classe")["html"]
ca0 = M.candidats_classes(e0["coulages"][0])
lignes0 = re.findall(r'<button class="pk-row([^"]*)"[^>]*data-choix="([^"]+)"[^>]*>.*?<span class="kg">([^<]*)</span>', sel0, re.S)
chk("sans âge prévu : les huit classes, l'âge où le premier objectif est atteint (le moteur), ✓ la classe du coulage, aucune étoile",
    [x[1] for x in lignes0] == list(L.CLASSES) and [x[2] for x in lignes0] == [C.fr(c["t"], 1) if c["t"] is not None else "—" for c in ca0]
    and [" cur" in x[0] for x in lignes0] == [c["classe"] == "C30/37" for c in ca0] and " opt" not in "".join(x[0] for x in lignes0), lignes0)
e_d = saisir(saisir(saisir(e0, "objectifs/0/mode", "mpa")["etat"], "objectifs/0/mpa", "15")["etat"], "objectifs/0/age", "7")["etat"]
sel1 = req(module="age", action="selecteur", etat=e_d, role="classe")["html"]
ca1 = M.candidats_classes(e_d["coulages"][0])
opt = [c["classe"] for c in ca1 if c["optimal"]]
chk("avec un âge prévu (15 MPa caractéristiques à J + 7) : ★ la plus petite classe qui tient (le moteur), les taux en pastille",
    len(opt) == 1 and re.search(rf'class="pk-row[^"]* opt"[^>]*data-choix="{re.escape(opt[0])}"', sel1) and "chip" in sel1, opt)
ch1 = req(module="age", action="choisir", etat=copy.deepcopy(e_d), role="classe", nom=opt[0])
chk("un clic retient la classe ; l'objectif en % la suit", ch1["ok"] and ch1["etat"]["coulages"][0]["classe"] == opt[0], ch1.get("erreur"))
chk("la ligne du premier objectif ouvre le sélecteur (data-pk « classe »)", 'data-pk="classe"' in bloc(r0["resultat"], 0))

# ------------------------------------------------------------------ 6. la note d'avant, l'échappement
print("\n=== 6. La note d'avant, plusieurs coulages, l'échappement ===")
v1 = calc(A.NOTE_V1)
chk("une note d'avant (version 1) : les noms des coulages gardés, les coulages neufs, l'avis dit une fois (puis retiré de l'état)",
    [c["nom"] for c in v1["etat"]["coulages"]] == ["Voile R+1", "Dalle R+2"] and v1["etat"]["coulages"][0]["classe"] == "C30/37"
    and v1["etat"]["coulages"][1]["classe"] == "C30/37" and "avis" in v1 and "refait sur la norme" in v1["avis"][0] and A.CLE_AVIS not in v1["etat"]
    and "avis" not in calc(v1["etat"]), v1.get("avis"))
chk("une note d'une version plus récente est refusée avec un message lisible",
    not req(module="age", action="calculer", etat={"version": 3, "coulages": [{}]})["ok"])
deux = req(module="age", action="ajouter", etat=e0)
chk("un coulage ajouté (« Coulage 2 ») ; la ligne de l'élément le dit ; le dernier ne se supprime pas",
    [c["nom"] for c in deux["etat"]["coulages"]] == ["Coulage 1", "Coulage 2"] and 'data-elements="2"' in deux["donnees"]
    and len(req(module="age", action="supprimer", etat=e0, index=0)["etat"]["coulages"]) == 1)
PIEGE = '<img src=x onerror=alert(1)>'
p1 = saisir(saisir(saisir(e0, "nom", PIEGE)["etat"], "objectifs/0/nom", PIEGE[:40])["etat"], "temperature/mode", "releve")
p1 = saisir(p1["etat"], "temperature/lieu", PIEGE)
frag = {k: p1[k] for k in ("resultat", "volets", "donnees", "elements", "phrase")}
frag["vues"] = "".join(v["svg"] + v["entete"] for v in p1["vues"])
fuites = [k for k, h in frag.items() if "<img" in h]
chk("un nom de coulage, un nom d'objectif et un lieu piégés sont échappés dans tous les fragments (et sur les dessins)", not fuites, fuites)
chk("la réponse est du JSON strict (ni NaN ni infini) pour chaque cas", all(json.loads(json.dumps(rep, allow_nan=False)) for rep in ECRANS.values()))

# ------------------------------------------------------------------ 7. pureté
print("\n=== 7. Pureté : sans numpy, streamlit, matplotlib, pandas, requests ===")
SONDE = r"""
import importlib.abc, json, sys
INTERDITS = ("numpy", "streamlit", "matplotlib", "pandas", "requests", "scipy")
class Refus(importlib.abc.MetaPathFinder):
    def find_spec(self, nom, chemin, cible=None):
        if nom.split(".")[0] in INTERDITS:
            raise ImportError("interdit : " + nom)
sys.meta_path.insert(0, Refus())
sys.path.insert(0, sys.argv[1])
from api_web import routeur as R
r = json.loads(R.traiter(json.dumps({"module": "age", "action": "nouveau"})))
print(json.dumps({"ok": r["ok"], "interdits": sorted(m for m in sys.modules if m.split(".")[0] in INTERDITS)}))
"""
p = subprocess.run([sys.executable, "-c", SONDE, RACINE], capture_output=True, text=True, timeout=120)
try:
    pur = json.loads(p.stdout.strip().splitlines()[-1])
except (ValueError, IndexError):
    pur = {"ok": False, "sortie": p.stdout[-300:] + p.stderr[-300:]}
chk("le module du site et le moteur se chargent et calculent quand numpy, streamlit, matplotlib, pandas, requests et scipy sont REFUSÉS à l'import",
    pur.get("ok") and not pur.get("interdits"), pur)

# ------------------------------------------------------------------ 8. la météo du lieu
print("\n=== 8. La météo du lieu (Open-Meteo, importée à la demande ; faux service au format documenté) ===")
BOUTON = re.compile(r'<button type="button" class="btn meteo( sm)?" data-meteo="([^"]*)" data-meteo-chemin="([^"]+)"( disabled)?>')


def boutons(r):
    return [(ch, json.loads(html.unescape(pl)), bool(gr), bool(sm)) for sm, pl, ch, gr in BOUTON.findall(r["donnees"])]


def navigateur(r, chemin="temperature/meteo", service=None):
    b = next(x for x in boutons(r) if x[0] == chemin)
    return FO.recuperer(b[1], service or FO.FauxService(AUJ))


e_m = saisir(e0, "temperature/mode", "meteo")
c_m = e_m["etat"]["coulages"][0]
bt = boutons(e_m)
chk("« Météo du lieu » : le lieu par défaut, le bouton porte le PLAN du moteur (géocodage, archive puis prévisions, coulage n° 0)",
    c_m["temperature"]["lieu"] == MT.LIEU_DEFAUT and len(bt) == 1 and not bt[0][2]
    and bt[0][1] == dict(MT.plan(MT.LIEU_DEFAUT, AUJ - _dt.timedelta(days=14), AUJ, AUJ), coulage=0)
    and "Météo pas encore récupérée" in e_m["resultat"], bt and bt[0][1])
chk("la date de fin du bétonnage est le début par défaut de la météo",
    boutons(saisir(e_m["etat"], "date", "02/11/2026"))[0][1]["debut"] == "2026-11-02")
v = navigateur(e_m)
o = saisir(e_m["etat"], "temperature/meteo", v)
c_o = o["etat"]["coulages"][0]
p_att = MT.plan(MT.LIEU_DEFAUT, "2026-10-24", "2026-11-07", AUJ)
chk("la récupération est lue par le moteur et GARDÉE : le relevé (15 jours), le lieu trouvé, la date de récupération",
    o["message"] is None and c_o["temperature"]["releve"] == MT.releve(MT.lire_journalier(p_att, v["reponses"]))
    and c_o["temperature"]["meteo"]["recupere"] == "2026-11-07T10:30" and c_o["temperature"]["mode"] == "meteo", o["message"])
t_o = texte(o["donnees"])
chk("l'écran dit d'où viennent les températures : le badge, la date de récupération et la position, T min / T moy / T max",
    "Bruxelles, Bruxelles-Capitale, Belgique — 15 j mesurés" in t_o and "Open-Meteo · récupérée le 07/11/2026 à 10:30 · 50,85° N · 4,35° E" in t_o
    and all(x in t_o for x in ("T min", "T moy", "T max")) and "Récupérer à nouveau la météo" in t_o, t_o[:300])
chk("la vue « Météo du lieu » dit Open-Meteo ; le tableau a une ligne par jour du profil, les 15 premières « mesuré »",
    o["vues"][1]["titre"] == "Météo du lieu" and "Open-Meteo" in o["vues"][1]["legende"]
    and o["vues"][2]["svg"].count(">mesuré<") == 15, [x["titre"] for x in o["vues"]])
chk("rechargée (.stab), la note se recalcule HORS LIGNE à l'identique", calc(json.loads(json.dumps(o["etat"])))["resultat"] == o["resultat"])
o3 = saisir(o["etat"], "temperature/releve", c_o["temperature"]["releve"].replace(";", ";1", 1))
chk("une température corrigée à la main : le calcul suit, la récupération reste, « corrigées à la main »",
    o3["message"] is None and o3["etat"]["coulages"][0]["temperature"]["meteo"] == c_o["temperature"]["meteo"] and "corrigées à la main" in o3["donnees"])
bh = [b for b in boutons(o) if b[0] == "temperature/meteo_horaire"]
oh = saisir(o["etat"], "temperature/meteo_horaire", navigateur(o, "temperature/meteo_horaire"))
tab_h = next(x["svg"] for x in oh["vues"] if x["cle"] == "tableau")
mh = M.calculer(oh["etat"]["coulages"][0])
chk("le détail horaire (petit bouton, la position sans géocodage) : gardé, T min h / T max h au tableau, la MINIMALE horaire sert au gel",
    len(bh) == 1 and bh[0][3] and "geocodage" not in bh[0][1] and oh["message"] is None and "T min h" in tab_h and mh["gel"]["base"] == "minimale"
    and "minimale horaire" in texte(oh["resultat"]), oh["message"])
chk("écran = moteur avec le détail horaire", not controle_ecran("détail horaire", oh["etat"]["coulages"][0], oh))
deux = req(module="age", action="dupliquer", etat=o3["etat"])
v_1 = navigateur(req(module="age", action="activer", etat=deux["etat"], index=0))
o_x = req(module="age", action="modifier", etat=copy.deepcopy(deux["etat"]), chemin=["temperature", "meteo"], valeur=v_1)
chk("une récupération revenue alors qu'un autre coulage est ouvert est refusée ; la copie garde ses corrections",
    o_x["ok"] and "Un autre coulage a été ouvert" in (o_x["message"] or "") and o_x["etat"] == deux["etat"], o_x.get("message"))
REFUS_M = [("lieu introuvable", lambda: (saisir(e_m["etat"], "temperature/lieu", "Atlantide")["etat"],), "Lieu introuvable : « Atlantide »"),
           ("une réponse de moins", lambda: (e_m["etat"], dict(v, reponses=v["reponses"][:1])), "Météo refusée"),
           ("le plan d'un autre lieu", lambda: (e_m["etat"], dict(v, plan=dict(v["plan"], lieu="Namur"))), "modifiés pendant la récupération"),
           ("sans plan", lambda: (e_m["etat"], {"reponses": []}), "Météo illisible"),
           ("le détail horaire avant la météo", lambda: (e_m["etat"], dict(v, plan=bh[0][1])), "Récupérez d'abord la météo")]
mal = []
for nom, fab, mot in REFUS_M:
    x = fab()
    base = x[0]
    val = x[1] if len(x) > 1 else FO.recuperer(boutons(calc(base))[0][1], FO.FauxService(AUJ))
    ch = ["temperature", "meteo_horaire" if "horaire" in nom else "meteo"]
    out = req(module="age", action="modifier", etat=copy.deepcopy(base), chemin=ch, valeur=val)
    if not out.get("ok") or mot not in (out.get("message") or "") or out["etat"] != base:
        mal.append((nom, out.get("message") or out.get("erreur")))
chk(f"{len(REFUS_M)} récupérations refusées : un message en français, la note intacte, jamais une exception", not mal, mal)
b6 = boutons(saisir(saisir(e_m["etat"], "temperature/debut", "01/12/2026")["etat"], "temperature/fin", "05/12/2026"))
chk("dates hors de portée : le bouton grisé, le message (horizon des prévisions)", b6 and b6[0][2] and "horizon des prévisions" in b6[0][1].get("erreur", ""), b6)
journal = [req(module="age", **dict(q, etat=copy.deepcopy(q.get("etat") or e0))) for q in A.PARCOURS]
chk(f"le parcours propre du module ({len(journal)} requêtes) : aucune erreur", all(x["ok"] for x in journal), [x.get("erreur") for x in journal if not x["ok"]])

# ------------------------------------------------------------------ 9. les mutations de l'écran
print("\n=== 9. Mutations de l'écran : une mise en forme fautive fait rougir les contrôles ===")


def rejoue():
    fautes = []
    for nom_cas, c in CAS.items():
        fautes += controle_ecran(nom_cas, c)
        fautes += controle_formules(calc({"version": 2, "coulages": [c], "actif": 0}), nom_cas)[0]
    return fautes


MUTATIONS = [
    ("l'échéance tronquée au jour", "_jplus", lambda f: (lambda t: f(None if t is None else math.floor(t)))),
    ("nominal et prudent confondus", "_prudent_txt", lambda f: (lambda r, o: f(r, dict(o, prudent={"t": o["t"], "instant": o["instant"]})))),
    ("l'instant arrondi à l'heure inférieure", "_instant", lambda f: (lambda iso, mot="vers": f(None if not iso else
                                                                       (_dt.datetime.fromisoformat(iso) - _dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M"), mot))),
    ("le taux recopié au lieu d'arrondi dans sa bande", "_taux", lambda f: (lambda o: None if o["taux"] is None else round(o["taux"] * 100 + 0.5))),
    ("une valeur substituée arrondie à deux chiffres", "_v", lambda f: (lambda x: f(float(f"{x:.2g}")))),
    ("la résistance prévue lue sur la mauvaise base", "_mpa", lambda f: (lambda x, nd=1: f(None if x is None else x + 8.0, nd))),
    ("les températures en °F", "_deg", lambda f: (lambda x, nd=1: f(None if x is None else x * 1.8 + 32, nd))),
    ("« Estimation » (confirmer avant une opération critique) n'est plus lue sous les blocs", "_methode",
     lambda f: (lambda r: re.sub(r'<div class="et-hyps">.*?</div></div>', "", f(r), flags=re.S))),
    ("la méthode et ce qui n'est pas couvert ne sont plus écrits (le volet disparaît)", "_methode",
     lambda f: (lambda r: re.sub(r"<details.*</details>", "", f(r), flags=re.S))),
    ("la méthode et ce qui n'est pas couvert reviennent sous les blocs, sans repli", "_methode",
     lambda f: (lambda r: re.sub(r"</?details[^>]*>|<summary>.*?</summary>", "", f(r), flags=re.S))),
]
for nom, cible, fab in MUTATIONS:
    orig = getattr(A, cible)
    setattr(A, cible, fab(orig))
    try:
        rouges = rejoue()
    except Exception as e:  # noqa: BLE001 — une exception compte comme un rouge
        rouges = [f"exception : {e}"]
    finally:
        setattr(A, cible, orig)
    chk(f"mutation « {nom} » : les contrôles rougissent ({len(rouges)} fautes)", bool(rouges), "aucune faute vue")
chk("sans mutation, les contrôles restent verts", not rejoue())

# ------------------------------------------------------------------ 10. les saisies relues telles que saisies (lot DH, étape 4, P11)
# Décision du bureau du 19/12/2026 : une SAISIE s'écrit telle que saisie (la température constante, l'âge et la
# résistance de l'essai, la marge, l'âge, le pourcentage et la cible en MPa d'un objectif) ; le T d'un JOUR selon sa
# source (la constante et le relevé : une saisie ; la prévision et le prolongement : un résultat à une décimale) ; une
# cible CALCULÉE (en % de f_ck) au dixième. L'écran, le dessin ET les messages du moteur.
from acier import ecriture as ECR  # noqa: E402  (la source de la copie nommée du moteur)
from api_web import dessin_age as DA  # noqa: E402


def plat10(h):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h or "")).replace("\u202f", " ").replace(NB, " ")
                  .replace("\u200b", "")).strip()


def tout10(r):
    return " | ".join([plat10(r.get(k, "")) for k in ("resultat", "donnees", "volets")]
                      + [plat10(v.get("entete", "")) + " " + plat10(v.get("svg", "")) for v in r.get("vues", [])])


def pas10(*pas):
    e = req(module="age", action="nouveau")["etat"]
    r = None
    for ch, v in pas:
        r = req(module="age", action="modifier", etat=e, chemin=ch, valeur=v)
        assert r.get("ok") and not r.get("message"), (ch, v, r.get("message"), r.get("erreur"))
        e = r["etat"]
    return tout10(r)


def sondes10():
    """Ce que l'écran écrit de chaque saisie sondée (vrai : relue telle que saisie partout où elle est écrite)."""
    t_T = pas10((["temperature", "T"], "8,125"))
    t_rel = pas10((["date"], "05/11/2026"), (["temperature", "mode"], "releve"),
                  (["temperature", "releve"], "2026-11-05;7,125\n2026-11-06;7,125;prévision\n2026-11-07;6,5"))
    t_obj = pas10((["objectifs", "0", "pct"], "70,125"), (["objectifs", "0", "age"], "3,125"), (["objectifs", "+"], "hors_gel"),
                  (["objectifs", "1", "mpa"], "5,125"))
    t_ess = pas10((["essai", "actif"], True), (["essai", "eprouvette"], "cylindre"), (["essai", "age"], "7,125"), (["essai", "mpa"], "18,725"))
    t_cube = pas10((["essai", "actif"], True), (["essai", "mpa"], "21,725"))
    t_marge = pas10((["temperature", "T"], "2"), (["marge"], "3,125"))
    t_froid = pas10((["temperature", "T"], "-19,875"))
    t_cible = pas10((["objectifs", "0", "mode"], "mpa"), (["objectifs", "0", "mpa"], "40,125"))
    t_meteo = pas10((["temperature", "T"], "8,125"), (["temperature", "mode"], "meteo"))
    return {
        "T constante : résumé, en-têtes, fenêtre, tableau jour par jour":
            "8,125 °C constante" in t_T and "Jour 0 constante 8,125 °C · constante" in t_T and "La température constante 8,125 °C" in t_T
            and " 0 8,125 constante " in t_T and not re.search(r"(?<![\d,])8,1(?![\d])", t_T.replace("T moy 8,1", "").replace("min 8,1", "").replace("max 8,1", "")),
        "la bande d'une température CONSTANTE : la saisie, une fois — ni moyenne, ni minimum, ni maximum (lot DH, étape 5, point 10 bis)":
            "T 8,125 °C constante · loi" in t_T and not re.search(r"T moy|(?<!\w)(?:min|max) 8,1", t_T),
        "la bande d'un RELEVÉ : le minimum et le maximum mesurés tels que saisis, la moyenne calculée à une décimale":
            bool(re.search(r"T moy \d+,\d °C · min [\d,]+ °C · max [\d,]+ °C", t_rel)) and "7,125 °C" in (re.search(r"T moy .*? loi", t_rel) or [""])[0],
        "le T d'un jour MESURÉ tel que saisi, d'une PRÉVISION à une décimale":
            "05/11/2026 7,125 mesuré" in t_rel and "7,125 °C · mesuré" in t_rel and "06/11/2026 7,1 prévision" in t_rel
            and "7,1 °C · prévision" in t_rel,
        "l'objectif : pourcentage, âge prévu et cible en MPa saisis": "70,125 % f ck" in t_obj and "J + 3,125" in t_obj
            and "Hors gel 5,125 MPa" in t_obj and "Hors gel 5,125 MPa · J+" in t_obj and "cible 5,125 MPa" in t_obj,
        "une cible CALCULÉE (70,125 % de 30 MPa) au dixième": "cible 21 MPa · 70,125 % de f ck" in t_obj,
        "l'essai sur cylindre : âge et résistance (écran, dessin, message du moteur)": "Essai à J + 7,125" in t_ess
            and "mesuré 18,725 MPa" in t_ess and "essai 18,725 MPa" in t_ess and "Essai : 18,725 MPa mesurés" in t_ess,
        "l'essai sur cube : la résistance du cube saisie": "(cube 21,725 ×" in t_cube,
        "la marge : dessin, fenêtre, message du moteur": "constante prudent (− 3,125 °C)" in t_marge
            and "Variante prudente : − 3,125 °C" in t_marge and "baissent de 3,125 °C" in t_marge,
        "le gel et le temps froid d'un jour constant (écran, messages du moteur)": "gel au jour 0 (−19,875 °C)" in t_froid
            and "Gel au jour 0 (moyenne du jour −19,875 °C)" in t_froid and "72 premières heures (moyenne du jour −19,875 °C" in t_froid,
        "la cible en MPa dans le message du moteur": "la cible (40,125 MPa) dépasse" in t_cible and "Décoffrage 40,125 MPa · non atteignable" in t_cible,
        "la température constante d'une météo à récupérer (écran, message du moteur)":
            "En attendant : 8,125 °C constante" in t_meteo and "température constante (8,125 °C)" in t_meteo,
    }


S10 = sondes10()
for nom, vu in S10.items():
    chk(f"§ 10 — {nom}", vu)
chk("§ 10 — la copie nommée du moteur (beton.maturite.moteur._saisie) écrit comme acier.ecriture.saisie, valeur par valeur "
    "(le moteur de l'âge ne charge que la bibliothèque standard)",
    all(M._saisie(v, nd, dec) == ECR.saisie(v, nd, dec) for v in (None, float("nan"), 0, -0.0, 0.0004, -0.0004, 0.0005, 8, 8.125,
                                                                    -19.875, 3.125, 1234.5, -1234.5, 999.9995, 12500, 2.675, 1.0005)
        for nd in (0, 1, 2) for dec in (2, 3)))
chk("§ 10 — les sources saisies sont NOMMÉES par le moteur (la constante, le relevé), et elles seules",
    M.SOURCES_SAISIES == ("mesure", "constante") and [k for k in M.SOURCES if M.t_saisi(k)] == ["mesure", "constante"])
# témoins de mutation : chaque règle retirée, la sonde le voit
for nom, mod_, attr, faux in (("le T d'un jour toujours en résultat", M, "t_saisi", lambda src: False),
                              ("la cible toujours au dixième", DA, "cible", lambda x, saisie: C.nb(x, 1)),
                              ("l'âge saisi à une décimale (C.nb(t, 1))", A, "_jplus",
                               lambda t, prevu=False: "—" if t is None else A._lie(f"J + {C.nb(t, 1) if prevu else C.fr(A._haut(t), 1)}")),
                              ("les messages du moteur à une décimale", M, "_saisie", lambda x, nd=0, dec=3: M._fr(x, max(nd, 1)))):
    vrai = getattr(mod_, attr)
    setattr(mod_, attr, faux)
    try:
        vu = sondes10()
    finally:
        setattr(mod_, attr, vrai)
    chk(f"§ 10 — témoin de mutation « {nom} » : la sonde le voit", not all(vu.values()), [k for k, v in vu.items() if not v])

# ------------------------------------------------------------------ 11. le titre de l'axe horizontal tient dans sa feuille
# (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ) au téléphone, avec la police de secours, « Jour depuis le bétonnage
# (0 : le jour du bétonnage) · » sortait du dessin : sa largeur se comptait à 92 % de la taille écrite. Elle est la PRUDENTE
# (C.largeur_ecran, à la taille écrite), et le titre se coupe devant sa parenthèse.
def titres_axe(dates):
    """[(vue, largeur de la feuille, [(ligne, x)])] : les lignes du titre de l'axe horizontal de chaque composition des deux
    graphiques (le texte gras de 15,5, centré, non tourné)."""
    e = req(module="age", action="nouveau")["etat"]
    r = req(module="age", action="modifier", etat=e, chemin=["date"], valeur="05/11/2026") if dates else req(module="age", action="calculer", etat=e)
    out = []
    for v in r["vues"][:2]:
        for W, corps in re.findall(r'<svg class="dx-[lme] age-graphe" viewBox="0 0 (\d+) \d+"[^>]*>(.*?)</svg>', v["svg"], re.S):
            out.append((v["cle"], float(W), [(t, float(x)) for x, t in re.findall(
                r'<text x="([\d.]+)" y="[\d.]+" text-anchor="middle" font-size="15.5"[^>]*font-weight="650">([^<]*)</text>', corps)]))
    return out


def titres_sortis(dates):
    return [(vue, W, t) for vue, W, ls in titres_axe(dates) for t, x in ls
            if x - C.largeur_ecran(t, DA.T_TITRE, True) / 2 < 0 or x + C.largeur_ecran(t, DA.T_TITRE, True) / 2 > W]


T11 = {d: titres_axe(d) for d in (False, True)}
chk("§ 11 — le titre de l'axe horizontal est écrit dans les six compositions (deux graphiques, trois feuilles), avec et sans dates",
    all(len(T11[d]) == 6 and all(ls for _v, _W, ls in T11[d]) for d in T11), {d: [(v, W, len(ls)) for v, W, ls in T11[d]] for d in T11})
chk("§ 11 — aucune ligne du titre ne sort de sa feuille, à la largeur PRUDENTE de la taille écrite (la police de secours)",
    not titres_sortis(False) and not titres_sortis(True), titres_sortis(False) + titres_sortis(True))
chk("§ 11 — une ligne du titre ne finit jamais sur « · » ; au téléphone, il se coupe devant sa parenthèse",
    not [t for d in T11 for _v, _W, ls in T11[d] for t, _x in ls if t.rstrip().endswith("·")]
    and [t for v, W, ls in T11[True] if v == "temperatures" and W == DA.LARGEUR_ETROITE for t, _x in ls]
    == ["Jour depuis le bétonnage", "(0 : le jour du bétonnage) · dates"],
    [ls for v, W, ls in T11[True] if W == DA.LARGEUR_ETROITE])
_vrai11 = DA.lignes_titre_x
DA.lignes_titre_x = lambda x, texte, largeur: C.replier(texte, 2 * min(x, largeur - x) - 8, DA.T_TITRE * 0.92, True)
try:
    _mut11 = titres_sortis(True)
finally:
    DA.lignes_titre_x = _vrai11
chk("§ 11 — témoin de mutation « la largeur comptée à 92 % » : la garde voit la ligne sortir de la feuille du téléphone",
    any(W == DA.LARGEUR_ETROITE for _v, W, _t in _mut11), _mut11)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
