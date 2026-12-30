# -*- coding: utf-8 -*-
"""Tests du module « Soudures » du site (api_web/soudures.py) — et sa PARITÉ GELÉE avec l'écran Streamlit.

Jusqu'au 27/12/2026, cette suite exécutait l'écran Streamlit RÉEL (``modules.soudures.show``, avec un faux « st » qui
enregistrait chaque widget, chaque texte, et déclenchait les rappels, les boutons, le tableau des cordons libres et
l'ouverture d'un fichier), et comparait les deux écrans : le calcul est le même par construction (les deux appelaient
``acier.soudures.etat.verifier``) ; ce qui pouvait diverger, c'était l'ÉTAT que chaque écran donnait au moteur et ce
qu'il AFFICHAIT. L'écran est retiré (migration vers le seul site, étape 3). Ce que la comparaison prouvait est gardé par
le GEL (tests/parite_gelee) : sur les mêmes cas, tirés des mêmes graines, ce que le site donne a l'empreinte prise le jour
du retrait — quand la suite d'origine était verte.

  A. LA RELECTURE d'une ligne du tableau des cordons libres (400 lignes, cellules vides et NaN) : gelée. (Les copies
     nommées — libellés, aides, options recopiés de l'écran — n'ont plus d'original : le site est leur source.)
  B. LE CALCUL ET L'AFFICHAGE : sur des cas tirés au hasard dans chaque configuration, l'état relu, le résultat du moteur
     AU BIT PRÈS et ce que la carte affiche (taux, quatre lectures, messages et leur gravité, tableau des cordons, détail
     par point, efforts réduits, formules) sont gelés ; ce que le site écrit reste comparé au MOTEUR (le taux par la règle
     du module, la couleur du statut, les réserves et les messages).
  C. LA SAISIE : les champs du site, leurs minimums et les options de leurs menus, par configuration et par variante ;
     les 1 328 saisies que la parité jouait dans l'écran (relevées avant son retrait :
     tests/parite_gelee/soudures_saisies.json), les boutons (+ Cas, copier, supprimer, k Eurocode, revenir à 100), le
     tableau des cordons libres et le fichier JSON — l'état que le site en tire est gelé ; les écarts VOULUS d'alors
     restent écrits, côté site.
  D. LE SITE AFFICHE CE QUE LE MOTEUR CALCULE : verdict, lignes, fenêtres de calcul, sélecteurs (✓ retenu, ★ optimal),
     refus d'une saisie hors domaine, note abîmée refusée, échappement, écriture française.
  E. MUTATIONS : chaque garantie ci-dessus rougit quand on casse ce qu'elle surveille.

Lancement : python3.12 tests/test_api_web_soudures.py (depuis la racine du dépôt).
"""
import contextlib
import copy
import dataclasses
import html
import json
import os
import random
import re
import sys
import types
import warnings

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.profiles import catalogue as CAT  # noqa: E402
from acier.soudures import affichage as AF  # noqa: E402
from acier.soudures import configurations as CF  # noqa: E402
from acier.soudures import controles as CT  # noqa: E402
from acier.soudures import criteres as K  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import formules as FO  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import routeur as RT  # noqa: E402
from api_web import soudures as S  # noqa: E402
from api_web import soudures_carte as SCT  # noqa: E402

from outils_gardes import lu_ecran as LE  # noqa: E402  (tests/ est le dossier du script : sys.path[0] avant l'insertion de la racine)

from parite_gelee import Gel, conclure  # noqa: E402

OK, KO = [], []
GEL = Gel("api_web_soudures")


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:600]}]" if info and not cond else ""))


def titre(t):
    print(f"\n== {t}")


def sans_blanc(s: str) -> str:
    return re.sub(r"[\s   ]+", "", html.unescape(s))


def texte(h: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", h))).strip()


NOMBRE = re.compile(r"−?-?\d[\d   ]*(?:,\d+)?")


def nombres(s: str):
    return [sans_blanc(x).replace("−", "-") for x in NOMBRE.findall(html.unescape(re.sub(r"<[^>]+>", " ", s)))]


# ====================================================================== tirage de cas
NUANCES = list(ET.nuances())
I_H = S.SM._profils("I/H")
CREUX = S.SM._profils("creux")


def tirer(rng: random.Random, cfg: str) -> dict:
    """Un cas au hasard dans le domaine de l'écran (ses minimums, ses listes)."""
    e = ET.nouvel_etat()
    cas = e["cas"][0]
    ET.changer_config(cas, cfg)
    p, ef, m = cas["params"], cas["efforts"], cas["methode"]
    U = rng.uniform
    m.update(mode=rng.choice([K.EUROCODE, K.ELS]), ec=rng.choice([K.DIRECTIONNELLE, K.SIMPLIFIEE]), gamma_M2=rng.choice([1.25, 1.25, 1.5]),
             k=rng.choice([100.0, 100.0, 80.0, 141.2]), g=rng.choice([9.81, 10.0]), gamma_F=rng.choice([1.5, 1.35]))
    p["nuance_A"], p["nuance_B"] = rng.choice(NUANCES), rng.choice(NUANCES)
    gorge = lambda: rng.choice([3.0, 4.0, 5.0, 6.0, 8.0] * 3 + [2.5])  # noqa: E731 — 2,5 mm : un cordon qui ne compte pas
    for k in list(ef):
        ef[k] = rng.choice([0.0, round(U(-80, 120), 1), round(U(1, 60), 1)])
    tr = lambda: {"n": rng.choice([0, 0, 0, 0, 2, 3, 5]), "l": float(rng.choice([40, 60, 80]))}  # noqa: E731
    if cfg == "C1":
        p.update(b=float(rng.choice([60, 100, 150])), tB=float(rng.choice([8, 10, 15])), tA=float(rng.choice([8, 12])), L_rec=float(rng.choice([60, 120, 200])),
                 a=gorge(), retours=rng.random() < .5, lateraux=rng.random() < .8, frontaux=rng.choice([0, 1, 2]), troncons=tr())
    elif cfg in ("C2", "C3", "C6"):
        p.update(a=gorge(), p=float(rng.choice([3, 4, 6, 8])), renfort=float(rng.choice([0, 0, 3])), jonction=rng.choice(list(CF.JONCTIONS)), troncons=tr())
        if cfg == "C2":
            p.update(l=float(rng.choice([100, 200, 300])), tB=float(rng.choice([8, 10, 20])), tA=float(rng.choice([10, 12])),
                     deux_cordons=rng.random() < .7, retours=rng.random() < .5)
        elif cfg == "C3":
            p.update(h=float(rng.choice([150, 200, 300])), t=float(rng.choice([8, 10, 15])), e=float(rng.choice([0, 80, 150])),
                     deux_cordons=rng.random() < .7, retours=rng.random() < .5, poteau=rng.choice(["plat", "HEB 200", "HEA 240", "IPE 300"]))
        else:
            p.update(profil=rng.choice(["SHS 100x100x5", "RHS 150x100x6.3", "CHS 114.3x5", "SHS 80x80x4"]), tp=float(rng.choice([10, 15, 20])))
            if p["profil"] not in CREUX:
                p["profil"] = "SHS 100x100x5"
    elif cfg == "C4":
        p.update(bx=float(rng.choice([150, 200, 300])), by=float(rng.choice([100, 150, 250])), t=float(rng.choice([8, 10])), a=gorge(),
                 xV=float(rng.choice([150, 250, 400])), yV=float(rng.choice([0, 75, 120])), retours=rng.random() < .5, troncons=tr(),
                 cotes=rng.sample(list(S.SM.COTES_C4), rng.choice([1, 2, 3, 4])), poteau=rng.choice(["plat", "HEB 200", "HEA 300"]))
    elif cfg == "C5":
        p.update(profil=rng.choice(["IPE 200", "IPE 300", "HEA 200", "HEB 160"]), a_f=gorge(), a_w=gorge(), p_f=float(rng.choice([4, 6])),
                 p_w=float(rng.choice([3, 4])), renfort_f=float(rng.choice([0, 3])), renfort_w=float(rng.choice([0, 2])),
                 semelles=rng.choice(list(S.SM.SEMELLES)), ame=rng.random() < .85, retours=rng.random() < .5,
                 jonction_semelles=rng.choice(list(CF.JONCTIONS)), jonction_ame=rng.choice(list(CF.JONCTIONS)),
                 troncons_semelles=tr(), troncons_ame=tr(), tp=float(rng.choice([12, 15, 20])))
    elif cfg == "C7":
        p.update(b=float(rng.choice([100, 150, 250])), t=float(rng.choice([8, 12, 20])), penetration=rng.choice(list(S.SM.PENETRATIONS)),
                 p=float(rng.choice([3, 5, 7])), deux_faces=rng.random() < .6)
    else:
        els = []
        for i in range(rng.choice([1, 2, 3])):
            if rng.random() < .3:
                els.append({"type": "arc", "nom": rng.choice(["", f"arc {i + 1}"]), "xc": float(rng.choice([0, 20])), "yc": 0.0, "r": float(rng.choice([40, 60])),
                            "ang1": float(rng.choice([0, 30])), "ang2": float(rng.choice([180, 360])), "a": gorge(), "cote": rng.choice([1, -1]),
                            "retours": False, "troncons": {"n": rng.choice([0, 0, 4]), "l": 40.0}})
            else:
                x = float(rng.choice([-60, 0, 60]) + 30 * i)
                els.append({"type": "segment", "nom": rng.choice(["", f"cordon {i + 1}"]), "x1": x, "y1": -100.0, "x2": x + rng.choice([0, 40]), "y2": 100.0,
                            "a": gorge(), "cote": rng.choice([1, -1]), "retours": False, "troncons": {"n": rng.choice([0, 0, 3]), "l": 50.0}})
        p.update(elements=els, xR=float(rng.choice([0, 20])), yR=float(rng.choice([0, -30])), zR=float(rng.choice([0, 0, 40])))
    cas["nom"] = rng.choice([cas["nom"], f"Cas <b>{cfg}</b> & « {rng.randint(1, 99)} »"])
    return e


# ====================================================================== lecture de l'écran du site
def comparable(res: dict) -> dict:
    """Ce que le moteur rend, sous une forme comparable AU BIT (les objets du moteur dépliés)."""
    e = res.get("efforts")
    m = res.get("methode")
    return {"statut": res.get("statut"), "taux_max": res.get("taux_max"), "gouvernant": res.get("gouvernant"),
            "chaines": res.get("chaines"), "points": res.get("points"), "proprietes": res.get("proprietes"),
            "comparaison": res.get("comparaison"), "messages": res.get("messages"), "resistances": res.get("resistances"),
            "efforts": None if e is None else (e.Vx, e.Vy, e.N, e.Mx, e.My, e.Mz, tuple(e.reference)),
            "methode": None if m is None else dataclasses.astuple(m), "acier": {k: v for k, v in (res.get("acier") or {}).items() if k not in ("A", "B")},
            "beta_Lw": res.get("beta_Lw"), "n_pleine": res.get("n_pleine"), "pleine": res.get("pleine")}


def taux_lu(titre: str, texte: str) -> str:
    """Le taux qu'un œil lit : le chiffre écrit ; au-delà de 999 % la brique écrit « > 999 % » et la valeur exacte au
    survol (attribut title, commun._taux_txt) — c'est elle qu'on compare."""
    t = titre if titre and texte.startswith("&gt;") else texte
    return re.sub(r"[\s\u00a0\u202f%]+", "", html.unescape(t))


def contenu_chip(h: str) -> str:
    """Le texte d'une pastille rendue par la brique (sans sa balise ni son title)."""
    return re.sub(r"^<span[^>]*>|</span>$", "", h)


def lecture_site(r: dict) -> dict:
    """Ce que le site affiche : son verdict, ses lignes, ses messages, ses tableaux, ses formules.

    (04/12/2026, l'écran « phrase » : le harnais SUIT) Tout est dans la CARTE unique (``r["resultat"]``) : le taux de sa
    pastille (``.sdr-taux``, la valeur exacte au survol au-delà de 999 %) et la couleur du verdict (``data-niveau``) ; ses
    volets repliés : les quatre lectures, les tableaux des cordons et des points (avant : deux vues du centre), les
    contrôles (avant : les réserves en avertissements — elles y sont, une ligne chacune, avec leur état), les messages, la
    portée ; la raison d'un calcul impossible ou interrompu (``.sdr-alerte``)."""
    h = r["resultat"]
    carte = re.search(r'<article class="sdr-carte" data-statut="(\w+)"(?: data-niveau="(\w*)")?', h)
    st = carte.group(1) if carte else ""
    v = re.search(r'<span class="sdr-taux" data-bande="\w"(?: title="([^"]*)")?>([^<]+)</span>', h)
    calcule = st in ("conforme", "non_conforme", "a_verifier")
    lectures = [(nom, sel, niv, taux_lu(ti, tx)) for nom, niv, ti, tx, sel in
                re.findall(r'<b>([^<]*)</b><span class="pct (\w)"(?: title="([^"]*)")?>([^<]+)</span></div><div class="l2">'
                           r'<span class="cmp">(méthode choisie ◀|à titre indicatif)</span>', h)]
    sans_sub = lambda t: html.unescape(re.sub(r"<sub>(.*?)</sub>", r"_\1", t))  # noqa: E731
    msgs = [(bool(g), sans_sub(t)) for g, t in re.findall(r'<div class="msg( grave)?">(.*?)</div>', h)]
    # les réserves du moteur : les lignes des contrôles qui ne sont pas « ok », hors résistance et pièces (graves)
    ctl = re.search(r'<details data-plan-volet="sdr-controles".*?</details>', h, re.S)
    if ctl:
        fam = ""
        for m in re.finditer(r'<div class="sdr-fam">([^<]*)</div>|<div class="sdr-l" data-etat="(\w+)"><b>[^<]*</b><div>(.*?)(?: · <small>.*?</small>)?</div></div>', ctl.group(0)):
            if m.group(1) is not None:
                fam = m.group(1)
            elif m.group(2) != "ok" and fam not in ("Résistance", "Pièces"):
                msgs.append((True, sans_sub(m.group(3))))
        por = re.search(r'<p class="sdr-portee-p">(.*?)</p>', ctl.group(0))
        if por:
            msgs.append((False, html.unescape(por.group(1))))
    # (un calcul impossible dit sa raison ; un verdict interrompu, « à corriger », la dit dans ses messages et compose sa
    #  question — « Deux cordons sur la même face : … » —, que le moteur ne nomme pas comme un message)
    raison = re.search(r'<p class="sdr-alerte">(.*?)</p>', h) if st == "impossible" else None
    volet = lambda cle: (re.search(rf'<details data-plan-volet="sdr-{cle}".*?</details>', h, re.S) or re.search("$", "")).group(0)  # noqa: E731
    cordons = re.findall(r'<tr class="(?:gov)?"><td class="nm">(.*?)<span>(.*?) · le plus chargé : (.*?)</span></td><td class="n">(.*?)</td>'
                         r'<td class="n">(.*?)</td><td class="n">(.*?)</td><td class="n">(.*?)</td><td class="n"><span class="chip (\w)"(?: title="[^"]*")?>(.*?)</span></td></tr>', volet("cordons"))
    points = re.findall(r'<tr class="(?:gov)?"><td class="nm">(.*?)<span>(.*?)</span></td>' + r'<td class="n">(.*?)</td>' * 5
                        + r'<td class="n"><span class="chip \w"(?: title="[^"]*")?>(.*?)</span></td>' * 4 + "</tr>", volet("points"))
    return {"eta": taux_lu(v.group(1) or "", v.group(2)) if v and calcule else None, "niveau": carte.group(2) if carte else None,
            "lectures": lectures, "messages": msgs, "raison": sans_sub(raison.group(1)) if raison else None, "cordons": cordons, "points": points}


def fr_msg(m: str) -> str:
    """L'oracle du test pour l'écriture française des messages du moteur : « 98.1 » → « 98,1 » (les renvois §x.y.z,
    « Tab. 4.1 », « tableau 3.3 ANB » et « fig. 4.1 » intacts — la figure, citée par les réserves de l'espacement depuis le
    03/12/2026) — écrit ici indépendamment de api_web/soudures.texte_fr."""
    return re.sub(r"(?<![§\d.,])(?<!Tab\. )(?<!tableau )(?<!fig\. )(\d+)\.(\d+)(?![\d.])", r"\1,\2", m)


def grave_oracle(m: str) -> bool:
    """L'oracle du test pour la GRAVITÉ d'un message du moteur : le tri de l'écran Streamlit (``_carte_resultat`` de
    modules/soudures.py : un avertissement pour un refus, un dépassement, un cordon qui ne compte pas, des tronçons qui ne
    tiennent pas ; une simple note sinon), recopié ici le jour de son retrait (27/12/2026) — écrit indépendamment de
    api_web/soudures.message_grave. Avant : lu sur l'écran lui-même (ses ``st.warning``)."""
    return m.startswith("Refus") or "DÉPASSÉ" in m or "ne compte pas" in m or "ne tiennent pas" in m


def eta_ecrit(t: float) -> str:
    """Le taux qu'un œil lit sur le site (03/12/2026, constat 5 : la règle unique du module, ``affichage.taux_texte``) ;
    au-delà de 999 %, la valeur exacte au survol, celle que la brique met dans son attribut title (``taux_lu``)."""
    titre_ = re.search(r'title="([^"]*)"', C._taux_txt(C.pct(t))[1])
    return taux_lu(titre_.group(1) if titre_ else "", html.escape(AF.taux_texte(t)))


def reserves_oracle(res: dict) -> list:
    """Les réserves que l'écran doit dire, relues ICI sur les contrôles du moteur (indépendamment de controles.reserves) :
    tout contrôle qui n'est pas « ok », hors résistance (le verdict la dit)."""
    return [c for c in res.get("controles", []) if c["etat"] != "ok" and c["famille"] not in ("resistance", "piece")]


def fx_nombres(h: str):
    """Les lignes « symbole = formule = valeurs = résultat » d'un fragment : leurs nombres, sans le résultat."""
    return [tuple(nombres(x)[:-1]) for x in re.findall(r'<div class="fx">(.*?)</div>', h)]


# ====================================================================== A. la relecture du tableau des cordons libres
# (27/12/2026, migration vers le seul site, étape 3) Les copies nommées — MODES, CRITERES, JONCTION_AIDE, COTES_C4, les
# aides des tronçons et du tableau, les options (frontaux, semelles, pénétration, gravité), les colonnes d'un élément
# libre — étaient comparées au source de l'écran Streamlit (modules/soudures.py) : l'écran est retiré, le site est leur
# source, ces cinq contrôles sont partis avec lui. La relecture d'une ligne du tableau, elle, est un COMPORTEMENT : elle
# était celle de l'écran sur 400 lignes tirées au hasard ; elle est gelée sur les mêmes lignes.
titre("A · La relecture d'une ligne du tableau des cordons libres — parité gelée avec l'écran Streamlit")
rng = random.Random(7)
NAN = float("nan")
relues = []
for i in range(400):
    row = {"type": rng.choice(["segment", "arc", None, "autre"]), "nom": rng.choice(["", "c1", None, NAN, 3])}
    for k in S.SM.COORDS_SEGMENT + S.SM.COORDS_ARC + ("a", "l"):
        row[k] = rng.choice([None, NAN, round(rng.uniform(-200, 200), 1), 0.0])
    row["cote"] = rng.choice([1, -1, 1.0, -1.0, None, NAN, 2, 0])
    row["n"] = rng.choice([None, NAN, 0, 3, 5.0])
    relues.append(S.element_depuis_ligne(row))
chk("une ligne du tableau des cordons libres est relue comme l'écran Streamlit le faisait (400 lignes, cellules vides et NaN) — "
    "parité gelée", GEL.tenir("A · la relecture de 400 lignes du tableau des cordons libres", relues))


# ====================================================================== B. parité gelée du calcul et de l'affichage
def site_du_cas(etat: dict):
    """Un cas sur le site : (ses écarts au MOTEUR — liste vide = aucun —, ce que la parité comparait, à geler).

    Jusqu'au 27/12/2026, la même note était ouverte dans l'écran Streamlit et comparée : l'état relu, le résultat du
    moteur au bit près, puis chaque chiffre affiché. L'écran est retiré : ce que le site donne — l'état, le résultat du
    moteur, la lecture de la carte (taux, niveau, quatre lectures, messages et gravité, tableau des cordons, détail par
    point), les efforts réduits et les formules — est GELÉ sur les mêmes cas ; les contrôles du site contre le moteur
    restent, ici."""
    out = []
    try:
        e_site = S.normaliser(copy.deepcopy(etat))
    except ValueError as x:
        return [f"le site refuse la note : {x}"], {"refus": str(x)}
    c_site = ET.cas_actif(e_site)
    res_site = ET.verifier(c_site)
    r = S.resultat(e_site)
    rw = lecture_site(r)
    t = res_site.get("taux_max")
    # (04/12/2026, constat 1) un verdict INTERROMPU (« à corriger », sans point gouvernant : un doublon) n'affiche aucun
    # taux, comme un refus
    if res_site["statut"] == ET.REFUS or not res_site.get("gouvernant"):
        if rw["eta"] is not None:
            out.append("calcul impossible ou interrompu : un taux est affiché")
    # (03/12/2026, constats 4 et 5) le site écrit le taux par la règle UNIQUE du module (affichage.taux_texte : une
    # décimale) et colore le verdict par le STATUT du moteur
    elif rw["eta"] != eta_ecrit(t) or rw["niveau"] != S.SR.niveau_cas(res_site):
        out.append(f"η site {rw['eta']} ≠ {AF.taux_texte(t)} ({rw['niveau']} ≠ {S.SR.niveau_cas(res_site)})")
    # les messages : ceux du moteur, avec leur gravité (le refus passe dans le verdict du site)
    site = {m: g for g, m in rw["messages"]}
    if rw["raison"] is not None:
        site[rw["raison"]] = True
    # (03/12/2026, constat 4) le site dit en avertissement les RÉSERVES du moteur (ses contrôles qui ne sont pas « ok », hors
    # résistance) ; un message qu'une réserve reprend n'est pas répété ; la PORTÉE se dit à la fin
    rs_ = reserves_oracle(res_site)
    attendu = {fr_msg(c["texte"]): True for c in rs_}
    attendu.update({fr_msg(m): grave_oracle(m) for m in res_site.get("messages", []) if not any(m in c["texte"] for c in rs_)})
    if res_site.get("portee") and res_site["statut"] != ET.REFUS:
        attendu[res_site["portee"]] = False
    if res_site["statut"] == ET.REFUS and not res_site.get("messages"):
        attendu["données manquantes"] = True
    # (lot DH, étape 5) le site pose l'indice d'un symbole (« f_y/γ_M0 ») et l'espace des milliers : la même phrase, sans sa notation
    site, attendu = ({LE.sans_notation(m): g for m, g in x.items()} for x in (site, attendu))
    if set(site) != set(attendu):
        out.append(f"messages : {sorted(set(site) ^ set(attendu))[:3]}")
    elif any(site[m] != attendu[m] for m in attendu if m != LE.sans_notation(rw["raison"] or "")):
        out.append("gravité des messages différente")
    # le tableau des cordons et le détail par point : chaque taux écrit par la règle du module
    for cw, ch in zip(rw["cordons"], res_site.get("chaines", [])):
        if sans_blanc(cw[8]) != sans_blanc(AF.taux_texte(ch["taux"])):
            out.append(f"cordon {cw[0]} : taux {cw[8]}")
    for pw, pt in zip(rw["points"], res_site.get("points", [])):
        for k, cle in enumerate(("taux_directionnelle", "taux_simplifiee", "taux_bureau", "taux")):
            if sans_blanc(pw[7 + k]) != sans_blanc(AF.taux_texte(pt[cle])):
                out.append(f"point {pw[:2]} : {cle}")
    # les efforts réduits au point de référence (cadre Efforts) et les formules de la carte : leurs nombres
    m = re.search(r"Au point de référence.*?</div>", r["donnees"])
    return out, {"etat": c_site, "moteur": comparable(res_site), "ecran": rw, "efforts": nombres(m.group(0)) if m else None,
                 "formules": sorted(set(fx_nombres(r["resultat"])))}


def parite_cas(cle: str, etat: dict, mutation=False) -> list:
    """Les écarts d'un cas (liste vide = parité) : ceux du site au moteur, et celui du site à son GEL, pris sous ``cle``
    le jour du retrait de l'écran Streamlit. ``mutation`` : la clé est rejouée sans être notée (``GEL.egal``)."""
    out, objet = site_du_cas(etat)
    if not (GEL.egal if mutation else GEL.tenir)(cle, objet):
        out.append(f"le site ne donne plus ce que donnait l'écran Streamlit (gel « {cle} »)")
    return out


titre("B · Sur des cas tirés au hasard : l'état, le calcul au bit près, les chiffres affichés — parité gelée avec l'écran Streamlit")
rng = random.Random(20261107)
N_PAR_CONFIG = 25
for cfg in CF.CONFIGS:
    ecarts, refus = [], 0
    for i in range(N_PAR_CONFIG):
        e = tirer(rng, cfg)
        x = parite_cas(f"B · {cfg} · cas {i + 1}", e)
        refus += ET.verifier(ET.cas_actif(ET.depuis_json(json.dumps(e))))["statut"] == ET.REFUS
        if x:
            ecarts.append((i, x[:3]))
    chk(f"{cfg} : {N_PAR_CONFIG} cas ({refus} calcul(s) impossible(s)) — états, résultats du moteur et affichages : parité gelée "
        "avec l'écran Streamlit", not ecarts, ecarts[:2])
# un cas « deux élements » : le résumé de la note est celui du cas le plus chargé, partout
e = tirer(random.Random(3), "C3")
e["cas"].append(tirer(random.Random(4), "C5")["cas"][0])
e["actif"] = 1
x = parite_cas("B · une note à deux cas", e)
chk("une note à deux cas : même parité sur le cas ouvert", not x, x[:2])


# ====================================================================== C. parité gelée de la saisie
def champs_site(donnees: str) -> dict:
    """Les champs du cadre Données du site : chemin → (sorte, minimum, options)."""
    out = {}
    for m in re.finditer(r'<(input|select|button)([^>]*?)data-chemin="([^"]+)"([^>]*)>', donnees):
        attrs = m.group(2) + m.group(4)
        chemin = html.unescape(m.group(3))
        sorte = re.search(r'data-sorte="(\w+)"', attrs)
        mini = re.search(r'data-min="([^"]+)"', attrs)
        d = out.setdefault(chemin, {"sorte": sorte.group(1) if sorte else ("ajout" if "addrow" in attrs else "bouton"), "min": None, "options": []})
        if mini:
            d["min"] = float(mini.group(1))
        v = re.search(r'data-valeur="([^"]*)"', attrs)
        if v and d["sorte"] == "choix":
            d["options"].append(html.unescape(v.group(1)))
    for chemin, opts in re.findall(r'<select data-chemin="([^"]+)" data-sorte="choix"[^>]*>(.*?)</select>', donnees, re.S):
        out[html.unescape(chemin)]["options"] = [html.unescape(x) for x in re.findall(r'<option value="([^"]*)"', opts)]
    return out


def variantes(cfg: str):
    """Les états qui montrent tous les champs d'une configuration : jonctions, tronçons, pénétration."""
    base = ET.nouvel_etat()
    ET.changer_config(base["cas"][0], cfg)
    out = [("défaut", base)]
    p = base["cas"][0]["params"]

    def avec(nom, **kw):
        e = copy.deepcopy(base)
        for k, v in kw.items():
            e["cas"][0]["params"][k] = v
        out.append((nom, e))
    if "jonction" in p:
        avec("partielle", jonction="partielle")
        avec("pleine", jonction="pleine")
    if cfg == "C5":
        avec("partielles", jonction_semelles="partielle", jonction_ame="partielle")
        avec("pleines", jonction_semelles="pleine", jonction_ame="pleine")
        avec("sans âme", ame=False)
    for k in S.SM.TRONCONS[cfg]:
        avec(f"{k} par tronçons", **{k: {"n": 3, "l": 50.0}})
    if cfg == "C7":
        out[0] = ("pleine", base)
        avec("partielle", penetration="partielle")
    if cfg in ("C3", "C4"):
        avec("sur plat", poteau="plat")
    return out


# (27/12/2026, migration vers le seul site, étape 3) Jusqu'au retrait de l'écran, trois contrôles par variante comparaient ses
# widgets aux champs du site : mêmes champs — aux écarts VOULUS près : C7 en pleine pénétration cache p et « deux faces »
# (ils ne servent ni au calcul ni au dessin) ; l'identification de la note PDF est celle de la note du site ; la feuille
# des préréglages, l'édition du référentiel, le plafond σ⊥ en compression, la gorge unique et les épaisseurs des pièces des
# cordons libres sont des ajouts du site —, mêmes minimums (min_value de l'écran, MINIMUMS, data-min), mêmes options des
# menus. Les champs du site — chemin, sorte, minimum, options — sont gelés ; le minimum écrit dans la page reste comparé
# à celui que le site applique.
titre("C · Les champs du site, leurs minimums, les options de leurs menus — configuration par configuration, variante par variante")
for cfg in CF.CONFIGS:
    for nom_v, e in variantes(cfg):
        site = champs_site(S.resultat(S.normaliser(copy.deepcopy(e)))["donnees"])
        chk(f"{cfg} · {nom_v} : parité gelée avec l'écran Streamlit — les champs du site, leurs minimums et les options de leurs menus",
            GEL.tenir(f"C · champs · {cfg} · {nom_v}", site), sorted(site)[:6])
        # les minimums : ce que la page écrit (data-min) est ce que le site applique (MINIMUMS) — hors des cordons libres
        # et de leur gorge unique, qui ont leurs propres bornes
        mins = []
        for ch, d in site.items():
            k = tuple(ch.split("/"))
            if d["sorte"] not in ("nombre", "entier") or k[:2] == ("params", "elements") or k == ("a",):
                continue
            m_nom = S.SM.MINIMUMS.get(("troncons", k[-1]) if k[0] == "params" and k[1].startswith("troncons") else k)
            if (d["min"] is None) != (m_nom is None) or (m_nom is not None and d["min"] != float(m_nom)):
                mins.append((ch, d["min"], m_nom))
        chk(f"{cfg} · {nom_v} : les minimums écrits dans la page (data-min) sont ceux que le site applique (MINIMUMS)", not mins, mins)
reachables = set()
for fam in S.SM._familles("I/H"):
    reachables |= {n for n, r in CAT.par_nom().items() if r["famille"] == fam}
chk("support : les deux menus du site (famille, puis taille) atteignent exactement la liste de l'écran", reachables == set(I_H))

# (27/12/2026, étape 3) Les saisies que la parité jouait dans l'écran Streamlit — pour chaque champ de l'écran, ses valeurs
# d'essai (une autre option, la case inversée, un texte piégé, deux nombres dans le domaine du champ), rappels de l'écran
# exécutés — ont été RELEVÉES avant son retrait, écrites comme le site les reçoit (tests/parite_gelee/soudures_saisies.json).
# Sur chacune, l'écran et le site menaient au même état : l'état que le site en tire est gelé, variante par variante.
with open(os.path.join(RACINE, "tests", "parite_gelee", "soudures_saisies.json"), encoding="utf-8") as fh:
    SAISIES = json.load(fh)["saisies"]
titre("C · Chaque saisie relevée dans l'écran Streamlit mène au même état qu'alors — parité gelée")
for cfg in CF.CONFIGS:
    n_essais, ecarts = 0, []
    for nom_v, e in variantes(cfg):
        etats = []
        for ch, v in SAISIES[cfg].get(nom_v, []):
            e_site = S.normaliser(copy.deepcopy(e))
            msg = S.modifier(e_site, ch.split("/"), v)
            n_essais += 1
            if msg:
                ecarts.append((nom_v, ch, v, msg))
            etats.append([ch, v, ET.cas_actif(e_site), e_site.get("identification")])
        if not GEL.tenir(f"C · saisies · {cfg} · {nom_v}", etats):
            ecarts.append((nom_v, "l'état après une saisie n'est plus celui du gel"))
    chk(f"{cfg} : {n_essais} saisies (nombres, cases, menus, côtés, tronçons, configuration, identification) — parité gelée avec "
        "l'écran Streamlit, même état", n_essais > 0 and not ecarts, ecarts[:3])
chk("les saisies relevées sont toutes rejouées : aucune configuration ni variante du relevé laissée de côté",
    {c: sorted(v) for c, v in SAISIES.items()} == {c: sorted(n for n, _ in variantes(c)) for c in CF.CONFIGS},
    {c: sorted(set(v) ^ {n for n, _ in variantes(c)}) for c, v in SAISIES.items()})

titre("C · Les boutons : ＋ Cas, copier, supprimer, choisir le cas, k Eurocode, revenir à 100, ouvrir un fichier — parité gelée")
e0 = tirer(random.Random(11), "C5")
e0["cas"][0]["methode"].update(mode=K.ELS, k=80.0, gamma_F=1.35)
for bouton, action in (("btn_new", ("ajouter", None)), ("btn_copy", ("dupliquer", None)), ("btn_kq", ["methode", "k_eurocode"]),
                       ("btn_k100", ["methode", "k_bureau"])):
    e_site = S.normaliser(copy.deepcopy(e0))
    if isinstance(action, tuple):
        S.gerer_elements(e_site, *action)
    else:
        S.modifier(e_site, action, 1)
    if bouton == "btn_new":
        # « ＋ Cas » : le site nomme le cas COURT (« S2 » : il tient dans la ligne de l'élément d'une tablette) ; l'écran
        # Streamlit le nommait « Cas 2 · Console fléchie »
        chk("« ＋ Cas » : le site nomme le cas court (« S2 ») — l'écran Streamlit le nommait « Cas 2 · Console fléchie »",
            e_site["cas"][-1]["nom"] == "S2", e_site["cas"][-1]["nom"])
        # (04/12/2026, l'écran « phrase », décision § 18.2 : ÉCART VOULU) le cas ajouté par le site est NEUF — la feuille des
        # préréglages, sans pièce ni cordon ni charge, la méthode du cas ouvert gardée ; l'écran Streamlit ajoutait la console
        # C3 et ses efforts par défaut. La note est gelée hors du cas ajouté ; le cas neuf est comparé à ce qu'il doit être.
        neuf = e_site["cas"][-1]
        chk("« ＋ Cas » (écart voulu) : le site ajoute un cas NEUF — aucun cordon, aucune charge, « Où sont les cordons ? », la méthode gardée",
            neuf["config"] == "C8" and not neuf["params"]["elements"] and not any(neuf["efforts"].values()) and (neuf.get("ecran") or {}).get("neuf")
            and neuf["methode"] == e_site["cas"][0]["methode"], json.dumps(neuf, ensure_ascii=False)[:200])
        e_site["cas"] = e_site["cas"][:-1]
        e_site["actif"] = 0
    chk(f"bouton {bouton} : parité gelée avec l'écran Streamlit, même note",
        GEL.tenir(f"C · bouton {bouton}", {"cas": e_site["cas"], "actif": e_site["actif"]}), json.dumps(e_site["cas"][-1], ensure_ascii=False)[:200])
e2 = copy.deepcopy(e0)
e2["cas"] += [tirer(random.Random(12), "C1")["cas"][0], tirer(random.Random(13), "C8")["cas"][0]]
for actif in range(3):
    e2["actif"] = actif
    e_site = S.normaliser(copy.deepcopy(e2))
    S.gerer_elements(e_site, "supprimer", actif)
    chk(f"supprimer le cas ouvert n° {actif + 1} sur 3 : parité gelée avec l'écran Streamlit, même note et même cas ouvert",
        GEL.tenir(f"C · supprimer le cas ouvert n° {actif + 1} sur 3", {"cas": e_site["cas"], "actif": e_site["actif"]}), e_site["actif"])
e_site = S.normaliser(dict(copy.deepcopy(e2), actif=0))
S.gerer_elements(e_site, "activer", 2)
chk("choisir le 3ᵉ cas : même cas ouvert", e_site["actif"] == 2, e_site["actif"])
# (28/12/2026, migration, étape 4 — la suite SUIT : « Importer un ancien fichier (.json) » ouvrait un fichier de l'ancienne
#  application ; le bouton et son lecteur d'écran sont retirés, décision du propriétaire. L'empreinte de la note obtenue quitte
#  le gel par une révision écrite. Une note du site se relit toujours par etat.depuis_json : S.normaliser.)
e_site = S.normaliser(copy.deepcopy(e0))
avant_ = json.dumps(e_site, sort_keys=True)
msg = S.modifier(e_site, ["import"], {"nom": "soudures_essai.json", "texte": ET.vers_json(e2)})
chk("le champ « import » n'existe plus : un fichier de l'ancienne application est refusé comme tout champ inconnu, la note intacte",
    bool(msg) and json.dumps(e_site, sort_keys=True) == avant_ and not hasattr(S, "_importer")
    and "Importer un ancien fichier" not in json.dumps(S.resultat(e_site), ensure_ascii=False), msg)

titre("C · Le tableau des cordons libres (C8) : chaque édition de l'écran a son équivalent sur le site — parité gelée")
e8 = ET.nouvel_etat()
ET.changer_config(e8["cas"][0], "C8")
e8["cas"][0]["params"]["elements"].append(dict(CF.ELEMENT_ARC, nom="arc 3", r=40.0))
# (chaque édition du tableau de l'écran — une cellule changée, une ligne ajoutée ou retirée — et son équivalent sur le site)
EDITIONS = [
    ("gorge de la 1re ligne", [(["params", "elements", "0", "a"], "7,5")]),
    ("x₂ de la 2e ligne", [(["params", "elements", "1", "x2"], "80")]),
    ("nom de la 1re ligne", [(["params", "elements", "0", "nom"], "gousset")]),
    ("côté de la 1re ligne", [(["params", "elements", "0", "cote"], "1")]),
    ("tronçons de la 3e ligne", [(["params", "elements", "2", "troncons", "n"], "4")]),
    ("longueur de tronçon", [(["params", "elements", "2", "troncons", "l"], "35")]),
    ("rayon de l'arc", [(["params", "elements", "2", "r"], "55")]),
    ("une ligne neuve (cellules vides)", [(["params", "elements", "+"], "segment")]),
    ("retirer la 1re ligne", [(["params", "elements", "0", "-"], 1)]),
]
for nom, ops in EDITIONS:
    e_site = S.normaliser(copy.deepcopy(e8))
    msgs = [S.modifier(e_site, ch, v) for ch, v in ops]
    b = ET.cas_actif(e_site)["params"]["elements"]
    chk(f"C8 · {nom} : parité gelée avec l'écran Streamlit, mêmes cordons libres", not any(msgs) and GEL.tenir(f"C · C8 · {nom}", b),
        (msgs, json.dumps(b, ensure_ascii=False)[:250]))
# les écarts VOULUS d'alors : un segment devenu arc gardait r = 0 dans l'écran Streamlit (qui le refusait ensuite) ; le site
# lui donne le rayon et les angles par défaut d'un arc
e_site = S.normaliser(copy.deepcopy(e8))
S.modifier(e_site, ["params", "elements", "0", "type"], "arc")
el_site = ET.cas_actif(e_site)["params"]["elements"][0]
chk("C8 · un segment devenu arc : le site lui donne r = 50 et 0 → 360° (l'écran Streamlit lui laissait r = 0, défaut écrit)",
    el_site["r"] == CF.ELEMENT_ARC["r"] and el_site["ang2"] == CF.ELEMENT_ARC["ang2"], el_site)
e_site = S.normaliser(copy.deepcopy(e8))
S.modifier(e_site, ["params", "elements", "2", "type"], "segment")
b = ET.cas_actif(e_site)["params"]["elements"][2]
chk("C8 · un arc devenu segment : le site lui donne le segment par défaut (0 ; 0) → (100 ; 0) (l'écran Streamlit en faisait un "
    "segment de longueur nulle)", (b["x1"], b["y1"], b["x2"], b["y2"]) == tuple(CF.ELEMENT_SEGMENT[k] for k in S.SM.COORDS_SEGMENT), b)
chk("C8 · deux cordons du même nom : refusé sur le site (l'écran Streamlit mêle leurs résultats, défaut écrit)",
    S.modifier(S.normaliser(copy.deepcopy(e8)), ["params", "elements", "1", "nom"], "cordon 1") is not None)


# ====================================================================== D. le site affiche ce que le moteur calcule
titre("D · Le site affiche ce que le moteur calcule")
rng = random.Random(99)
ecarts = []
for cfg in CF.CONFIGS:
    for _ in range(4):
        e = S.normaliser(tirer(rng, cfg))
        r = S.resultat(e)
        res = ET.verifier(ET.cas_actif(e))
        if res["statut"] == ET.REFUS:
            if r["resume"]["niveau"] != "x" or "Calcul impossible" not in r["resultat"]:
                ecarts.append((cfg, "refus mal dit"))
            continue
        if not res.get("gouvernant"):
            # (04/12/2026, constat 1) le verdict interrompu d'un doublon : « À corriger », sans taux, ni ligne par cordon
            # (l'écran « phrase » : le statut de la carte, sa pastille « — » ; le harnais SUIT)
            if r["resume"]["niveau"] != "c" or r["resume"]["taux"] is not None or '<span class="sdr-statut">À corriger' not in r["resultat"] \
                    or re.search(r'<span class="sdr-taux"[^>]*>[^<—]*%', r["resultat"]):
                ecarts.append((cfg, "verdict interrompu mal dit"))
            continue
        # (03/12/2026) le résumé : le taux écrit par la règle du module, en nombre (affichage.taux_nombre), la couleur du STATUT
        if r["resume"]["taux"] != AF.taux_nombre(res["taux_max"]) or r["resume"]["niveau"] != S.SR.niveau_cas(res):
            ecarts.append((cfg, "résumé"))
        # (04/12/2026, l'écran « phrase » : le harnais SUIT) une ligne par cordon dans le volet « Cordons » de la carte (avant :
        # une ligne du résultat et sa fenêtre de calcul) ; le calcul du point gouvernant, écrit comme à la main, dans la carte
        volet_c = re.search(r'<details data-plan-volet="sdr-cordons".*?</details>', r["resultat"], re.S)
        volet_c = volet_c.group(0) if volet_c else ""
        for i, ch in enumerate(res["chaines"]):
            ligne = re.search(rf'<td class="nm">{re.escape(C.esc(ch["nom"]))}<span>.*?<span class="chip (\w)"(?: title="([^"]*)")?>([^<]+)</span></td></tr>', volet_c)
            if not ligne or taux_lu(ligne.group(2) or "", ligne.group(3)) != eta_ecrit(ch["taux"]) or ligne.group(1) != C.niveau(ch["taux"]):
                ecarts.append((cfg, f"ligne {ch['nom']}"))
        gov = re.findall(r'<tr class="gov">', volet_c)
        if len(gov) != 1 or '<div class="fx">' not in r["resultat"]:
            ecarts.append((cfg, f"{len(gov)} lignes gouvernantes"))
chk("8 configurations × 4 cas : résumé, une ligne par cordon dans la carte (taux et couleur du moteur), une seule gouvernante, le calcul écrit",
    not ecarts, ecarts[:4])

# (04/12/2026) la note neuve n'a plus de cas par défaut (décision § 18.2) : la console C3 d'avant, par son gabarit
e = S._etat_demo("C3")
r = S.resultat(e)
res = ET.verifier(ET.cas_actif(e))
g = res["gouvernant"]
subs = {s.nom: s for s in FO.critere(res, g)}
chk("le verdict écrit la vérification gouvernante, valeur ≤ limite (σ_c = 218,5 ≤ 360,0 N/mm²)",
    f"σ<sub>c</sub> = {C.fr(subs['σ_c'].res, 1)} ≤ {C.fr(subs['lim_c'].res, 1)} N/mm²" in r["resultat"])
# (l'écran « phrase » : les formules du point gouvernant sont dans la carte, volet « Pourquoi » — le harnais SUIT)
fen = r["resultat"]
chk("la carte porte les formules substituées du moteur (σ_c, lim_c, η_c, |f|, σ⊥, A_w)",
    all(x in fen for x in ("√(105,8² + 3 × (105,8² + 31,58²))", "360/(0,8 × 1,25)", "218,5/360", "2 × 5 × 190")))
chk("un nombre négatif au carré s'écrit entre parenthèses : √(0² + (−157,9)² + 747,9²)", "√(0² + (−157,9)² + 747,9²)" in fen and "+ −157,9²" not in fen)
chk("les quatre lectures sont dans la carte (directionnelle, simplifiée, ELS k = 100, ELS k Eurocode)", 'data-plan-volet="sdr-lectures"' in r["resultat"]
    and all(x in r["resultat"] for x in ("EC3 directionnelle", "EC3 simplifiée", "ELS bureau k = 100", "ELS k Eurocode = 141")))
# (04/12/2026, l'écran « phrase », cahier § 8.4 : ÉCART VOULU) deux vues — Assemblage (le dessin du moteur pour un gabarit,
# schemas.vues) et Efforts ; les tableaux des cordons et des points sont passés dans la carte, la vue « gorge » n'est plus
chk("les vues : Assemblage (le dessin du moteur, schemas.vues) et Efforts", [v["cle"] for v in r["vues"]] == ["assemblage", "efforts"]
    and r["vues"][0]["svg"].startswith("<svg") and 'data-sd-vue="assemblage"' in r["vues"][0]["svg"], [v["cle"] for v in r["vues"]])

# le sélecteur de gorge : trié, ✓ retenu, ★ la plus petite qui tient — chaque ligne recalculée par le moteur
h = S.selecteur(e, "gorge-a")
noms = re.findall(r'data-choix="([^"]+)"', h)
vals = [float(x.split("= ")[1].split(" ")[0].replace(",", ".")) for x in noms]
cur = re.findall(r'class="pk-row cur[^"]*" data-choix="([^"]+)"', h)
opt = re.findall(r'class="pk-row[^"]*opt" data-choix="([^"]+)"', h)
attendu = None
for v in sorted(set(S.SM.GORGES) | {5.0}):
    c = copy.deepcopy(ET.cas_actif(e))
    c["params"]["a"] = v
    rr = ET.verifier(c)
    if rr["taux_max"] <= 1 and not rr.get("cordons_exclus"):
        attendu = v
        break
chk("sélecteur de gorge : trié par épaisseur, retenu ✓ (a = 5 mm), optimal ★ = la plus petite qui tient (recalculée)",
    vals == sorted(vals) and cur == ["a = 5 mm"] and opt == [f"a = {C.nb(attendu)} mm"], (cur, opt, attendu))
S.choisir_section(e, "gorge-a", opt[0])
chk("choisir la gorge ★ : la note la prend", ET.cas_actif(e)["params"]["a"] == attendu)
e5 = S.normaliser(tirer(random.Random(5), "C5"))
ET.cas_actif(e5)["efforts"].update(N=0.0, Vz=60.0, Vy=0.0, My=30.0, Mz=0.0, T=0.0)
h = S.selecteur(e5, "profil", ["IPE"])
masses = [float(x.replace(",", ".").replace(" ", "")) for x in re.findall(r'<span class="kg">([^<]+)</span>', h)]
chk("sélecteur de profilé (C5) : trié par masse, ✓ et ★ marqués", masses == sorted(masses) and 'class="pk-row cur' in h and " opt\"" in h)
best = re.findall(r'class="pk-row[^"]*opt" data-choix="([^"]+)"', h)[0]
c = copy.deepcopy(ET.cas_actif(e5))
c["params"]["profil"] = best
rr = ET.verifier(c)
legers = [n for n, r_ in CAT.par_nom().items() if r_["famille"] == "IPE" and r_["masse"] < CAT.par_nom()[best]["masse"]]
plus_legers_tiennent = []
for n in legers:
    c2 = copy.deepcopy(ET.cas_actif(e5))
    c2["params"]["profil"] = n
    r2 = ET.verifier(c2)
    if r2["statut"] != ET.REFUS and r2["taux_max"] <= 1:
        plus_legers_tiennent.append(n)
chk("★ du profilé = le plus léger qui tient (aucun plus léger ne tient)", rr["taux_max"] <= 1 and not plus_legers_tiennent, (best, plus_legers_tiennent))
S.choisir_section(e5, "profil", best)
chk("choisir le profilé ★ : la note le prend", ET.cas_actif(e5)["params"]["profil"] == best)

def console() -> dict:
    """(04/12/2026) La console C3 d'avant, que la note neuve ouvrait : la note neuve n'a plus de cas par défaut (décision
    § 18.2, la feuille des préréglages) ; les contrôles qui suivent partent de la console, par son gabarit."""
    return S._etat_demo("C3")


titre("D · Les refus : ce que l'écran Streamlit n'accepte pas, ou ramène en silence à autre chose")
e = console()
avant = json.dumps(e, sort_keys=True)
cas_refus = [(["params", "a"], "0,5", "Au moins 1 mm"), (["params", "h"], "5", "Au moins 10 mm"), (["params", "e"], "-10", "Au moins 0 mm"),
             (["params", "a"], "abc", "Nombre illisible"), (["methode", "gamma_M2"], "0,9", "Au moins 1"), (["methode", "g"], "9,8", "9,81 ou 10"),
             (["methode", "mode"], "autre", "Méthode inconnue"), (["config"], "C9", "Configuration inconnue"), (["params", "jonction"], "soudée", "Jonction inconnue"),
             (["params", "nuance_A"], "S999", "Nuance inconnue"), (["params", "poteau"], "HEB 999", "Poteau inconnu"), (["params", "inconnu"], "1", "Champ inconnu"),
             (["efforts", "Z"], "1", "Effort inconnu"), (["params", "troncons", "n"], "0", "Au moins 1"), (["params", "troncons", "n"], "2,5", "entier")]
for ch, v, attendu in cas_refus:
    msg = S.modifier(e, ch, v)
    chk(f"refus de {'/'.join(ch)} = {v} : « {attendu}… », la note reste intacte", bool(msg) and attendu in msg and json.dumps(e, sort_keys=True) == avant, msg)
chk("une valeur au minimum est acceptée (a = 1 mm, e = 0)", S.modifier(e, ["params", "a"], "1") is None and S.modifier(e, ["params", "e"], "0") is None)
for quoi, mut in (("g = 9,8 N/kg (l'écran affiche 9,81 et calcule 9,8)", lambda c: c["methode"].__setitem__("g", 9.8)),
                  ("un côté de cordon libre = 2 (l'écran le ramène à +1)", None),
                  ("une gorge de 0,5 mm (l'écran s'arrête sur une erreur)", lambda c: c["params"].__setitem__("a", 0.5)),
                  ("une nuance inconnue (le moteur prendrait S235)", lambda c: c["params"].__setitem__("nuance_A", "S999")),
                  ("une jonction inconnue", lambda c: c["params"].__setitem__("jonction", "x")),
                  ("une méthode inconnue", lambda c: c["methode"].__setitem__("mode", "x"))):
    n = console()
    if mut is None:
        ET.changer_config(n["cas"][0], "C8")
        n["cas"][0]["params"]["elements"][0]["cote"] = 2
    else:
        mut(n["cas"][0])
    rep = json.loads(RT.traiter(json.dumps({"module": "soudures", "action": "calculer", "etat": n})))
    chk(f"note venue d'un fichier avec {quoi} : refusée, et le site dit pourquoi", not rep["ok"] and "abîmée" in rep["erreur"], rep.get("erreur"))

titre("D · Les effets de saisie de l'écran, et l'écriture")
e = console()
S.modifier(e, ["params", "troncons", "on"], True)
chk("cocher « par tronçons » : n = 1 (comme l'écran : max(1, n))", ET.cas_actif(e)["params"]["troncons"]["n"] == 1)
S.modifier(e, ["params", "troncons", "n"], "4")
S.modifier(e, ["params", "troncons", "on"], False)
chk("décocher : n = 0 (continu)", ET.cas_actif(e)["params"]["troncons"]["n"] == 0)
S.modifier(e, ["methode", "k_eurocode"], 1)
kq = K.k_equivalent_eurocode(360.0, 0.8, 1.25, 1.5, 9.81)
chk("« Prendre la valeur Eurocode » : k = round(k équivalent, 1) = 141,2", ET.cas_actif(e)["methode"]["k"] == round(kq["k_kg_mm_cm"], 1) == 141.2)
S.modifier(e, ["methode", "k_bureau"], 1)
chk("« Revenir à 100 »", ET.cas_actif(e)["methode"]["k"] == K.K_BUREAU)
S.gerer_elements(e, "ajouter")
# (04/12/2026, décision § 18.2 : ÉCART VOULU) « ＋ Cas » ajoute un cas NEUF (la feuille des préréglages), la méthode gardée
chk("« ＋ Cas » : un cas neuf (« Où sont les cordons ? ») qui garde la méthode du cas ouvert", ET.cas_actif(e)["config"] == "C8" and len(e["cas"]) == 2
    and (ET.cas_actif(e).get("ecran") or {}).get("neuf") and ET.cas_actif(e)["methode"] == e["cas"][0]["methode"])
S.gerer_elements(e, "supprimer", 1)
S.gerer_elements(e, "supprimer", 0)
chk("le dernier cas ne se supprime pas", len(e["cas"]) == 1)
chk("message du moteur à la française : « 98.1 N/mm² » → « 98,1 N/mm² », les renvois §4.5.3.2 intacts",
    S.SR.texte_fr("k = 98.1 N/mm² (EN 1993-1-8 §4.5.3.2, Tab. 4.1) ; 12.5 mm") == "k = 98,1 N/mm² (EN 1993-1-8 §4.5.3.2, Tab. 4.1) ; 12,5 mm")
e = console()
ET.cas_actif(e)["methode"]["mode"] = K.ELS
r = S.resultat(e)
chk("ELS : le message du moteur s'écrit 98,1 et 138,6 N/mm² sur le site (98.1 dans l'écran Streamlit)", "98,1 N/mm²" in r["resultat"] and "98.1" not in r["resultat"])
e = console()
ET.changer_config(ET.cas_actif(e), "C6")
S.modifier(e, ["params", "troncons", "on"], True)
r = S.resultat(e)
chk("calcul impossible : la carte dit la RAISON (le refus du moteur), une fois, pas la première note venue",
    re.search(r'<span class="sdr-statut">Calcul impossible</span>.*?<p class="sdr-alerte">Refus', r["resultat"], re.S) is not None
    and r["resultat"].count("Refus :") == 1, r["resultat"].count("Refus :"))

titre("D · Échappement : un nom saisi ne devient jamais du code")
piege = '<img src=x onerror="alert(1)">&<script>'
e = console()
S.modifier(e, ["nom"], piege)
ET.changer_config(ET.cas_actif(e), "C8")
ET.cas_actif(e)["nom"] = piege
S.modifier(e, ["params", "elements", "0", "nom"], piege)
r = S.resultat(e)
tout = json.dumps({k: v for k, v in r.items() if k != "resume"}, ensure_ascii=False)
chk("nom de cas et nom de cordon piégés : échappés dans tous les fragments HTML (vues et encart compris)", "<img" not in tout and "<script" not in tout,
    re.findall(r".{40}<img.{20}", tout)[:2])
chk("le résumé de la note est du TEXTE (la page l'échappe) : le nom y est tel quel", piege in r["resume"]["gouvernant"])

titre("D · Lot A : l'acier de référence dit la valeur RETENUE et son domaine d'épaisseur (NBN EN 1993-1-1 ANB, option a)")


def ecran_acier(config, params, efforts=None):
    """La note d'un cas : (colonne de gauche, résultat, fenêtres de calcul)."""
    e_ = console()
    ET.changer_config(ET.cas_actif(e_), config)
    ET.cas_actif(e_)["params"].update(params)
    ET.cas_actif(e_)["efforts"].update(efforts or {})
    r_ = S.resultat(e_)
    # (l'écran « phrase » : les hypothèses des fenêtres de calcul sont dans la carte, volet « Référentiel » — le harnais SUIT)
    return r_["donnees"], r_["resultat"], r_["resultat"]


def ctl_aciers_affiches() -> list:
    """Les écarts (liste vide : juste) : rubrique Aciers, texte de la pleine pénétration, hypothèses des fenêtres."""
    ko = []
    don, _, vol = ecran_acier("C3", {"nuance_A": "S355", "nuance_B": "S355"})
    if "f<sub>u</sub> = 470 N/mm² (pièce B, S355 de 10 mm : 3 ≤ t ≤ 100 mm, tableau 3.3 ANB)" not in don:
        ko.append("rubrique Aciers : f_u 470 et sa bande")
    if "f<sub>u</sub> = 470 N/mm² (pièce B, S355 de 10 mm : 3 ≤ t ≤ 100 mm, tableau 3.3 ANB)" not in vol:
        ko.append("hypothèses des fenêtres : f_u 470 et sa bande")
    don, _, vol = ecran_acier("C2", {"tB": 30.0, "tA": 30.0, "jonction": "pleine"}, {"N": 400.0, "M": 0.0})
    if "f<sub>y</sub> = 225 N/mm² (pleine pénétration ; pièce B, S235 de 30 mm : 16 &lt; t ≤ 40 mm, tableau 3.3 ANB)" not in don:
        ko.append("rubrique Aciers : f_y 225 et sa bande")
    if "f<sub>y</sub>/γ<sub>M0</sub> (§4.7.1), f<sub>y</sub> = 225 N/mm² (pièce B, S235 de 30 mm : 16 &lt; t ≤ 40 mm, tableau 3.3 ANB)" not in don:
        ko.append("texte de la pleine pénétration : f_y 225 et sa bande")
    if "f<sub>y</sub> = 225 N/mm² (pièce B, S235 de 30 mm" not in vol:
        ko.append("hypothèses des fenêtres : f_y 225")
    don, _, _ = ecran_acier("C8", {"nuance_A": "S355", "nuance_B": "S355"})
    if "f<sub>y</sub> : sans objet" not in don or "épaisseur non saisie : 3 ≤ t ≤ 100 mm" not in don:
        ko.append("cordons libres : f_y sans objet, f_u de 3 à 100 mm")
    return ko


chk("rubrique Aciers, pleine pénétration et hypothèses : la valeur retenue (S355 : f_u 470 ; S235 de 30 mm : f_y 225) et sa bande d'épaisseur",
    not ctl_aciers_affiches(), ctl_aciers_affiches())
don, res_h, _ = ecran_acier("C1", {"tA": 300.0})
chk("une épaisseur au-delà du tableau (S235 de 300 mm) : l'écran ne s'arrête pas, le verdict dit le refus du moteur (tableau 3.3 ANB)",
    "Calcul impossible" in res_h and "tableau 3.3 ANB" in res_h and "Acier de référence impossible" in don)
e = console()
ET.cas_actif(e)["params"]["tA"] = 300.0
ET.changer_config(ET.cas_actif(e), "C1")
ET.cas_actif(e)["params"]["tA"] = 300.0
chk("… et le bouton « Prendre la valeur Eurocode » refuse avec la raison au lieu de planter",
    "Acier de référence impossible" in (S.modifier(e, ["methode", "k_eurocode"], 1) or ""))

# ====================================================================== E. mutations
titre("E · Mutations : chaque garantie rougit quand on casse ce qu'elle surveille")


@contextlib.contextmanager
def mutant(obj, nom, valeur):
    ancien = getattr(obj, nom)
    setattr(obj, nom, valeur)
    try:
        yield
    finally:
        setattr(obj, nom, ancien)


def parite_globale(n=3, cfgs=None, mutation=False) -> int:
    """Le nombre d'écarts sur ``n`` cas par configuration (graine fixe) ; chaque cas a sa clé au gel, au nom de la liste des
    configurations jouées. ``mutation`` : les clés sont rejouées sans être notées."""
    r_ = random.Random(424242)
    total = 0
    for cfg in cfgs or CF.CONFIGS:
        for i in range(n):
            total += len(parite_cas(f"E · {'+'.join(cfgs or ['toutes'])} × {n} · {cfg} · cas {i + 1}", tirer(r_, cfg), mutation))
    return total


chk("sans mutation, la parité tient (contrôle du contrôle)",
    parite_globale(2) + parite_globale(3, ["C8"]) + parite_globale(3, ["C1", "C6", "C7"]) == 0)
with mutant(S.SM, "acier_du_cas", lambda cas: (ET.acier_cordon(cas["params"]), "")):
    chk("mutation : l'écran calcule l'acier sans la configuration (la plus grande épaisseur pour les deux pièces) → le contrôle de l'acier affiché rougit",
        bool(ctl_aciers_affiches()))
with mutant(ET, "texte_fy", lambda ac: "t ≤ 16 mm"):
    chk("mutation : la bande de f_y toujours « t ≤ 16 mm » → le contrôle de l'acier affiché rougit", bool(ctl_aciers_affiches()))
vrai_ligne = S.element_depuis_ligne
with mutant(S, "element_depuis_ligne", lambda row: dict(vrai_ligne(row), cote=-1)):
    chk("mutation : la relecture des cordons libres met côté −1 → la parité C8 rougit", parite_globale(3, ["C8"], True) > 0)
with mutant(S.SM, "nature_chaine", lambda c: "l − 2a"):
    chk("mutation : la nature des cordons écrite toujours « l − 2a » → le tableau des cordons rougit", parite_globale(3, ["C1", "C6", "C7"], True) > 0)
def cas_fixe(cfg, methode=None, **params):
    e_ = ET.nouvel_etat()
    ET.changer_config(e_["cas"][0], cfg)
    e_["cas"][0]["params"].update(params)
    e_["cas"][0]["methode"].update(methode or {})
    return e_


CAS_MESSAGES = [cas_fixe("C5", a_w=2.5), cas_fixe("C1", a=2.5), cas_fixe("C3", {"mode": K.ELS}), cas_fixe("C3", troncons={"n": 2, "l": 40.0})]
chk("les cas à messages (cordons qui ne comptent pas, refus, ELS, espacement) : parité sans mutation",
    sum(len(parite_cas(f"E · cas à messages {i + 1}", x)) for i, x in enumerate(CAS_MESSAGES)) == 0)
# (03/12/2026, constat 4) les avertissements en couleur sont les RÉSERVES du moteur (ses contrôles qui ne sont pas « ok ») : un
# message qu'une réserve reprend n'est plus répété ; la mutation porte sur elles (avant : ``message_grave``, qui ne colore plus que
# les messages restants)
# (04/12/2026, l'écran « phrase ») les réserves se disent dans le volet « Contrôles » de la carte, une ligne par contrôle : la
# mutation les retire (la carte ne garde que la famille « Résistance »)
with mutant(SCT, "FAMILLES", ((CT.RESISTANCE, "Résistance"),)):
    chk("mutation : plus aucune réserve dite (la carte ne liste plus les contrôles) → la parité des messages rougit",
        sum(len(parite_cas(f"E · cas à messages {i + 1}", x, True)) for i, x in enumerate(CAS_MESSAGES)) > 0)
# (lot DH, étape 3, P7) le moteur écrit ses nombres à la française au moment où il compose (``acier/soudures/affichage.py``) :
# le filet de la carte (``texte_fr``) n'a plus rien à rattraper — le neutraliser ne change plus la parité. La mutation porte
# donc sur la SOURCE : un résultat du moteur remis au point (``affichage.F`` à l'anglaise) → des messages au point, que
# le contrôle de tests/test_soudures_francais.py (``anglais`` : texte_fr(t) == t) voit.
sys.path.insert(0, os.path.join(RACINE, "tests"))
import test_soudures_francais as TSF  # noqa: E402
_RES_MESSAGES = lambda: [r_ for x in CAS_MESSAGES for r_ in TSF.verifier_tous(x)]  # noqa: E731
chk("les cas à messages : chaque message et contrôle du moteur est déjà à la française (texte_fr n'y change rien)",
    not TSF.anglais(_RES_MESSAGES()), TSF.anglais(_RES_MESSAGES())[:3])
with mutant(AF, "F", lambda x, n=1: f"{x:.{n}f}"):
    chk("mutation : un message du moteur remis au point à sa source (affichage.F à l'anglaise : « 98.1 N/mm² ») → rouge",
        len(TSF.anglais(_RES_MESSAGES())) > 0)
with mutant(S, "_normaliser_c8", lambda cas: None):
    chk("mutation : le site ne relit plus le tableau C8 comme l'écran → l'état diverge", parite_globale(3, ["C8"], True) > 0)
mins = dict(S.SM.MINIMUMS)
S.SM.MINIMUMS[("params", "a")] = 0.5
e = console()
chk("mutation : minimum de la gorge à 0,5 → a = 0,7 mm passe alors que l'écran le refuse (le contrôle des minimums le voit)",
    S.modifier(e, ["params", "a"], "0,7") is None and S.SM.MINIMUMS[("params", "a")] != 1.0)
S.SM.MINIMUMS.clear()
S.SM.MINIMUMS.update(mins)
vrai_gerer = S.gerer_elements


def gerer_mute(etat, action, index=None):
    vrai_gerer(etat, action, index)
    if action == "ajouter":
        etat["cas"][-1]["methode"] = ET.methode_defaut()


with mutant(S, "gerer_elements", gerer_mute):
    e_site = S.normaliser(copy.deepcopy(e0))
    S.gerer_elements(e_site, "ajouter")
    chk("mutation : « ＋ Cas » ne garde plus la méthode → le contrôle de la méthode gardée rougit (la méthode du cas ajouté diffère)",
        e_site["cas"][-1]["methode"] != e_site["cas"][0]["methode"])
vrai_methode = S._methode


def methode_mutee(cas, k, valeur):
    vrai_methode(cas, k, valeur)
    if k == "k_eurocode":
        cas["methode"]["k"] = round(cas["methode"]["k"])
with mutant(S, "_methode", methode_mutee):
    e_site = S.normaliser(copy.deepcopy(e0))
    S.modifier(e_site, ["methode", "k_eurocode"], 1)
    chk("mutation : k Eurocode arrondi à l'unité → la comparaison au gel du bouton rougit",
        not GEL.egal("C · bouton btn_kq", {"cas": e_site["cas"], "actif": e_site["actif"]}))
# les parenthèses ont UNE écriture depuis le lot NA4 4/7 (constat 12 de NA3) : la règle du moteur partagé
# (acier/substitution.parentheses), que la forme numérique de chaque substitution suit — l'écran ne les remet plus
from acier import substitution as SUB  # noqa: E402
with mutant(SUB, "parentheses", lambda t: t):
    fen = S.resultat(console())["resultat"]
    chk("mutation : sans la règle, « + −157,9² » revient (le contrôle de l'écriture le voit)", "+ −157,9²" in fen)


# ====================================================================== F. relecture indépendante (07/11/2026)
titre("F · Relecture : saisies hors de portée, notes abîmées, indices des dessins, signe moins, arrondi des limites")


def huge_refuse() -> bool:
    """Une gorge, un effort, une coordonnée C8 de 1e300 : refus propre (message), note intacte — l'écran Streamlit s'arrête
    sur decimal.InvalidOperation (vérifié) et le site, sans borne, rendait une erreur Python au lieu d'un résultat."""
    ok = True
    for cfg, ch in (("C3", ["params", "a"]), ("C3", ["efforts", "V"]), ("C8", ["params", "elements", "0", "x1"])):
        e_ = cas_fixe(cfg)
        e_ = S.normaliser(e_)
        avant = copy.deepcopy(e_)
        msg = S.modifier(e_, ch, "1e300")
        ok &= bool(msg) and "portée" in msg and e_ == avant
    rr = json.loads(RT.traiter(json.dumps({"module": "soudures", "action": "modifier", "etat": console(), "chemin": ["efforts", "V"], "valeur": "1e300"})))
    return ok and rr["ok"] and rr["message"] and rr["resume"]["taux"] == 60.7       # (03/12/2026 : la règle unique du taux ; avant : 61)


chk("une saisie hors de portée (1e300 : gorge, effort, coordonnée C8) est refusée avec un message, la note intacte", huge_refuse())
with mutant(S.SM, "BORNE", float("inf")), warnings.catch_warnings():
    warnings.simplefilter("ignore")              # le moteur déborde : numpy le signale, c'est attendu ici
    try:
        rouge = not huge_refuse()
    except Exception:  # noqa: BLE001 — sans borne, le moteur déborde : c'est ce que le contrôle doit voir
        rouge = True
    chk("mutation : sans borne, 1e300 passe et le moteur déborde (le contrôle le voit)", rouge)
mauvais = cas_fixe("C3", h=1e300)
try:
    S.normaliser(mauvais)
    lu = "relue"
except ValueError as x:
    lu = str(x)
chk("une note .stab qui porte 1e300 est refusée en français (« un nombre entre −1 000 000 et 1 000 000 »)", "un nombre entre" in lu, lu)

e_ = console()
m_n = S.modifier(e_, ["params", "troncons", "n"], str(S.SM.N_TRONCONS_MAX + 1))
m_ok = S.modifier(e_, ["params", "troncons", "n"], str(S.SM.N_TRONCONS_MAX))
chk(f"tronçons : n ≤ {S.SM.N_TRONCONS_MAX} (au-delà, une ligne et une fenêtre par tronçon rendent l'écran illisible), écrit en data-max",
    bool(m_n) and m_ok is None and f'data-chemin="params/troncons/n" data-sorte="entier" inputmode="decimal" value="{S.SM.N_TRONCONS_MAX}" data-min="1" data-max="{S.SM.N_TRONCONS_MAX}"'
    in S.resultat(e_)["donnees"], (m_n, m_ok))

abimees = {"un cas illisible": {"version": 1, "cas": [None]}, "cas ouvert illisible": dict(console(), actif="a"),
           "params illisible": {"cas": [dict(ET.nouveau_cas("C3"), params=[1])]},
           "n'est pas un nombre lisible": cas_fixe("C8", elements=[dict(CF.ELEMENT_SEGMENT, x1="abc", troncons={"n": 0, "l": 60.0})])}
lus = {}
for attendu, note in abimees.items():
    r_ = json.loads(RT.traiter(json.dumps({"module": "soudures", "action": "calculer", "etat": note})))
    lus[attendu] = r_.get("erreur", "")
chk("note abîmée : le refus est écrit en français (cas illisible, cas ouvert, params, coordonnée C8), jamais un message Python",
    all(k in v and "object has no attribute" not in v and "invalid literal" not in v for k, v in lus.items()), lus)
try:
    S.gerer_elements(console(), "activer", "a")
    g_ = "accepté"
except ValueError as x:
    g_ = str(x)
chk("ouvrir le cas « a » : refus clair (« cas inconnu »)", g_.startswith("cas inconnu"), g_)
e2 = console()
S.gerer_elements(e2, "ajouter")
sup = []
for idx in (99, -3):
    try:
        S.gerer_elements(e2, "supprimer", idx)
        sup.append("supprimé")
    except ValueError as x:
        sup.append(str(x))
chk("supprimer le cas 99 ou −3 : refusé (ramené dans la liste, il supprimait un autre cas)", len(e2["cas"]) == 2 and all(x.startswith("cas inconnu") for x in sup), sup)
e_ = console()
try:
    S.choisir_section(e_, "gorge-a", "a = 1e300 mm")
    c_ = "accepté"
except ValueError as x:
    c_ = str(x)
chk("sélecteur : « a = 1e300 mm » n'est plus lu « a = 1 mm » (le nom entier est lu)", c_ != "accepté" and e_["cas"][0]["params"]["a"] == 5.0, c_)
e8 = S.normaliser(cas_fixe("C8"))
n8 = len(e8["cas"][0]["params"]["elements"])
m8 = [S.modifier(e8, ["params", "elements", i, "-"], 1) for i in ("-1", "7", "x")]
chk("C8 : retirer le cordon « -1 », « 7 » ou « x » est refusé en français (« -1 » retirait le dernier en silence)",
    all(m == "Cordon inconnu" for m in m8) and len(e8["cas"][0]["params"]["elements"]) == n8, m8)
S.choisir_section(e_, "gorge-a", "a = 6 mm")
chk("sélecteur : « a = 6 mm » retient 6 mm", e_["cas"][0]["params"]["a"] == 6.0)


def sans_indices(svg: str) -> str:
    """Un dessin, ses indices remis en « _x », le texte de retour à sa ligne remis à plat."""
    svg = re.sub(r'<tspan dy="[\d.]+" font-size="[\d.]+">([^<]*)</tspan>', r"_\1", svg)
    return re.sub(r'<tspan dy="-[\d.]+">([^<]*)</tspan>', r"\1", svg)


# (lot DH, étape 5, E2 : le contrôle SUIT) le kit de dessin compose lui-même l'indice de ses symboles, pour l'écran comme pour la
# note (``schemas.vers_svg`` ; ``S.indices_svg`` n'a plus que l'encart à composer) : ``a_plat``, la même vue sans cette composition
a_plat = lambda t: [(str(t), False)]  # noqa: E731
ecarts_svg, avec_indice = [], 0
for cfg in CF.CONFIGS:
    e_ = cas_fixe(cfg)
    res_ = ET.verifier(e_["cas"][0])
    site_ = {v["cle"]: v["svg"] for v in S.SR.vues(res_)}
    # (étape 6, 29/12/2026 — la suite SUIT : le kit des schémas a pris son fichier ; c'est là que la composition de l'indice se remplace)
    from acier.assemblages import schemas_kit as KD  # noqa: E402
    from acier.soudures import schemas as SC  # noqa: E402
    with mutant(KD, "morceaux_indice", a_plat):
        bruts = {k: SC.svg(d, f"sdr_{k}") for k, _t, d in SC.vues(res_)}
    for k, brut in bruts.items():
        avec_indice += site_[k] != brut
        if sans_indices(site_[k]) != brut or re.search(r">[^<]*\b[A-Za-z]_[A-Za-z0-9]", site_[k]):
            ecarts_svg.append((cfg, k))
chk("dessins : les symboles du moteur (h_p, V_y, b_pl, t_p…) s'écrivent avec leur indice ; rien d'autre ne change (texte, traits, cotes)",
    not ecarts_svg and avec_indice >= 8, (ecarts_svg, avec_indice))
chk("dessins : un nom saisi (« plat_A ») n'est pas pris pour un symbole", S.SM.indices_svg('<text font-size="10">plat_A · h_p</text>').startswith('<text font-size="10">plat_A · h<tspan'))
# (04/12/2026, l'écran « phrase », cahier § 8.4 : ÉCART VOULU) l'encart de la gorge n'est plus une vue du site ; le moteur le
# dessine toujours (schemas.vues, l'écran Streamlit) — son écriture des indices est contrôlée sur le SVG que S.vues en rend
enc = next(v["svg"] for v in S.SR.vues(ET.verifier(console()["cas"][0])) if v["cle"] == "gorge")
chk("encart de la gorge : σ_c ≤ fu/(βw·γM2) écrit σ<sub>c</sub> ≤ f<sub>u</sub>/(β<sub>w</sub>·γ<sub>M2</sub>) (tspans)",
    "fu/" not in enc and ">u</tspan>" in enc and ">w</tspan>" in enc and ">M2</tspan>" in enc)
with mutant(S.SM, "indices_svg", lambda s: s), mutant(KD, "morceaux_indice", a_plat):
    brut = S.resultat(cas_fixe("C3"))["vues"][0]["svg"]
    chk("mutation : sans indices, « h_p = 200 » revient dans le dessin (le contrôle le voit)", re.search(r">[^<]*\bh_p", brut) is not None)

r_ = S.resultat(console())
# (l'écran « phrase » : le détail par point et le calcul écrit sont dans la carte — le harnais SUIT)
pts = re.search(r'<details data-plan-volet="sdr-points".*?</details>', r_["resultat"], re.S).group(0)
eff = re.search(r"Au point de référence.*?</div>", r_["donnees"]).group(0)
chk("signe moins typographique « − » dans le détail par point, les efforts réduits et le calcul écrit (−105,8 ; −60 kN, la même écriture partout)",
    "−105,8" in pts and not re.search(r">-\d", pts) and "−60 kN" in eff and "−60 kN" in r_["resultat"] and "−60,0" not in eff + r_["resultat"] and not re.search(r"[ >(]-\d", eff))

e_ = cas_fixe("C3", {"mode": K.ELS})
r_ = S.resultat(e_)
fen = r_["resultat"]                    # (l'écran « phrase » : le tableau et le calcul écrit sont dans la carte)
# (l'écran « phrase » : plus de tableau de la fenêtre de calcul ; la limite se lit dans le verdict écrit de la carte)
lim_tab = re.search(r"F<sub>adm</sub> = ([^<]*N/mm)", fen).group(1)
lim_fx = re.search(r"F<sub>adm</sub></span>.*?<span class=\"r\">([^<]*)</span>", fen).group(1)
chk("ELS : la limite du tableau et du verdict s'écrit comme la formule du moteur (F_adm = 98,1 × 5 = 490,5 → « 491 N/mm » partout)",
    lim_tab == lim_fx == "491 N/mm" and "F<sub>adm</sub> = 491 N/mm" in r_["resultat"], (lim_tab, lim_fx))
# l'arrondi au pair (format Python) : l'ancienne règle de C.fr — commun.fr arrondit désormais comme le moteur
with mutant(S.SM, "_fr_moteur", lambda x, nd: f"{x:,.{nd}f}".replace(",", "\u202f").replace(".", ",")):
    r_m = S.resultat(e_)
    chk("mutation : la limite arrondie au pair (format Python, l'ancien C.fr) → « 490 » à côté de « 491 » (le contrôle le voit)",
        "F<sub>adm</sub> = 490 N/mm" in r_m["resultat"])
with mutant(S.SM, "_fr_moteur", lambda x, nd: C.fr(x, nd)):
    chk("commun.fr écrit la limite comme le moteur : « 491 N/mm » (490,5, demi vers l'extérieur)", "F<sub>adm</sub> = 491 N/mm" in S.resultat(e_)["resultat"])

e_ = cas_fixe("C6", troncons={"n": 1, "l": 60.0})
h_ = S.resultat(e_)["resultat"]
chk("messages du moteur : « M_x », « f_vw,d » écrits avec leur indice (M<sub>x</sub>) ; refus et avertissements compris",
    "M<sub>x</sub>" in h_ and "M_x" not in h_)
e_ = cas_fixe("C3", {"mode": K.ELS})
h_ = S.resultat(e_)["resultat"]
chk("message ELS : f<sub>vw,d</sub>/1,5", "f<sub>vw,d</sub>/1,5" in h_)
ax5, ax3 = S.SM.correspondance_axes("C5"), S.SM.correspondance_axes("C3")
chk("C5 : la correspondance des efforts saisis et du repère du joint est LUE au moteur (V_z → V_y, M_y → M_x, T → M_z ; C3 : V → −V_y)",
    ("V_z", "V_y", 1) in ax5 and ("M_y", "M_x", 1) in ax5 and ("T", "M_z", 1) in ax5 and ("V", "V_y", -1) in ax3, (ax5, ax3))
d5, d8 = S.resultat(cas_fixe("C5"))["donnees"], S.resultat(cas_fixe("C8"))["donnees"]
face5 = S.resultat(cas_fixe("C5"))["vues"][0]["svg"]
chk("C5 : le cadre Efforts dit que « V_z saisi » est le « V_y » de la vue de face (même effort, deux repères) ; rien en C8",
    "V<sub>z</sub> devient V<sub>y</sub>" in d5 and "devient" not in d8 and 'V<tspan dy="' in face5)
css = open("site/web/css/modules/soudures.css", encoding="utf-8").read()
chk("la pastille η du verdict ne se comprime pas sous une comparaison longue (pleine pénétration)", ".verdict .chip.xl { flex-shrink: 0; }" in css)

# ====================================================================== G. l'établi compact
titre("G · L'établi compact (la mise en forme des poutres, 12/11/2026)")
e = console()
r = S.resultat(e)
d, h = r["donnees"], r["resultat"]
SEC2 = ' data-secondaire="1"'


def rubriques(x):
    return re.findall(r'<div class="sec( open)?" data-sec="([^"]+)"( data-secondaire="1")?>', x)


def sans_nom(c):
    return {k: v for k, v in c.items() if k != "nom"}


chk("un cas neuf s'appelle « S1 » (court : il tient dans la ligne de l'élément) ; le moteur le nomme « C3 · Console fléchie » ; tout le reste "
    "de la note neuve est celle du moteur", e["cas"][0]["nom"] == S.NOM_DEFAUT == "S1" and ET.nouvel_etat()["cas"][0]["nom"] == "C3 · Console fléchie"
    and sans_nom(e["cas"][0]) == sans_nom(ET.nouvel_etat()["cas"][0]) and sans_nom(e) == sans_nom(ET.nouvel_etat()) | {"cas": e["cas"]}, e["cas"][0]["nom"])
# (04/12/2026, l'écran « phrase » : le harnais SUIT) l'établi compact des soudures (la ligne du cas, ses rubriques, une ligne de
# résultat par cordon et sa fenêtre, l'en-tête technique des vues) devient la disposition « phrase » — la phrase et ses mots,
# leurs éditeurs rendus cachés (les MÊMES champs, aux mêmes chemins : la parité de C ci-dessus), le dessin, une seule carte.
# Les garanties de ce bloc sont gardées là où elles ont encore un sens ; tests/test_soudures_phrase.py porte la phrase.
EDS = {m.group(1): m.group(2) for m in re.finditer(r'<section class="sdr-ed[^"]*" data-sd-ed="(\w+)"[^>]*>(.*?)</section>', d, re.S)}
chk("la phrase : le mot du cas (« S1 ▾ ») et la pièce (« Console fléchie C3 ») ; chaque champ de l'écran Streamlit dans l'éditeur de son mot "
    "(dimensions, soudure, charge, méthode, aciers)",
    re.search(r'data-sd-mot="cas"[^>]*>S1 ▾</button>', d) is not None and re.search(r'data-sd-mot="piece"[^>]*>[^<]*C3</button>', d) is not None
    and 'data-chemin="params/h"' in EDS.get("dims", "") and 'data-chemin="params/a"' in EDS.get("forme", "")
    and 'data-chemin="efforts/V"' in EDS.get("charge", "") and 'data-chemin="methode/gamma_M2"' in EDS.get("methode", "")
    and 'data-chemin="params/nuance_A"' in EDS.get("acier", ""), sorted(EDS))
d8 = S.resultat(cas_fixe("C8"))["donnees"]
chk("cordons libres (C8) : le tableau des cordons libres dans l'éditeur du mot « forme »",
    re.search(r'data-sd-ed="forme"[^>]*>.*?data-chemin="params/elements/0/x1"', d8, re.S) is not None, "")
e_t = console()
S.modifier(e_t, ["params", "troncons", "on"], True)
d_t = S.resultat(e_t)["donnees"]
chk("les explications longues sont au survol de ⓘ, plus en paragraphes : ce que fait l'assemblage, ce que change la méthode, les tronçons, "
    "les cordons libres",
    f'title="{C.esc(CF.CONFIGS["C3"]["description"])}"' in d and 'title="Efforts de calcul (ELU) : EN 1993-1-8 §4.5.3' in d
    and f'title="{C.esc(S.SM.TRONCONS_AIDE)}"' in d_t and 'class="hint">' + C.esc(S.SM.TRONCONS_AIDE) not in d_t
    and '<div class="grp">Segments et arcs<span class="aide" title="Chaque ligne est un segment (P1 → P2)' in d8, "")
chk("la tête de la carte : le taux, le statut, la méthode et la portée ; plus de phrase sous le titre de la page",
    '<span class="sdr-portee">EC3 directionnelle · les cordons</span>' in h and r["phrase"] == "", h[:200])
res_g = ET.verifier(ET.cas_actif(e))
g_ = res_g["gouvernant"]
subs_ = {x.nom: x for x in FO.critere(res_g, g_)}
cmp_att = f"σ<sub>c</sub> = {C.fr(subs_['σ_c'].res, 1)} ≤ {C.fr(subs_['lim_c'].res, 1)} N/mm²"
VC = re.search(r'<details data-plan-volet="sdr-cordons".*?</details>', h, re.S)
L_ = re.findall(r'<tr class="(gov)?"><td class="nm">([^<]+)<span>', VC.group(0) if VC else "")
chk("une ligne par cordon dans la carte (volet « Cordons »), une seule gouvernante ; la carte écrit la vérification gouvernante",
    [x[1] for x in L_] == ["cordon droit", "cordon gauche"] and [bool(x[0]) for x in L_].count(True) == 1 and cmp_att in h, (L_, cmp_att))
chk("les quatre lectures dans la carte (volet « Les quatre lectures »), mêmes efforts", 'data-plan-volet="sdr-lectures"' in h)
r5 = S.resultat(cas_fixe("C5"))
chk("C5 : la ligne « Profilé soudé » de la carte porte le profilé (il se choisit) ; la phrase dit les efforts saisis",
    re.search(r'<b>Profilé soudé</b><button class="prof" data-pk="profil"', r5["resultat"]) is not None
    and "sur la platine · t<sub>p</sub> = " in r5["resultat"] and re.search(r'data-sd-mot="charge"[^>]*><span>(?:[^<]|</?sub>)*kN', r5["donnees"]) is not None,
    re.search(r'data-sd-mot="charge"[^>]*>[^<]*', r5["donnees"]))
chk("plus de cadre « Dans cette note » ; pas de statut de note (la carte et le mot du cas le disent)", r["elements"] == "" and r["statut_html"] == "")
e2_ = console()
S.gerer_elements(e2_, "ajouter")
d2_ = S.resultat(e2_)["donnees"]
chk("ajouter un cas : « S2 », ouvert ; le mot du cas les liste (S1, S2)", [c["nom"] for c in e2_["cas"]] == ["S1", "S2"] and e2_["actif"] == 1
    and 'data-activer="0"' in d2_ and 'data-activer="1"' in d2_, [c["nom"] for c in e2_["cas"]])
S.gerer_elements(e2_, "dupliquer", 0)
chk("copier S1 (par son rang) : la copie s'insère juste après lui, et s'ouvre", [c["nom"] for c in e2_["cas"]] == ["S1", "S1 (copie)", "S2"]
    and e2_["actif"] == 1, [c["nom"] for c in e2_["cas"]])
S.gerer_elements(e2_, "ajouter")
chk("le cas ajouté prend le premier nom libre : « S4 » (trois cas dans la note)", e2_["cas"][-1]["nom"] == "S4", e2_["cas"][-1]["nom"])
e_c = console()
ET.changer_config(ET.cas_actif(e_c), "C1")
chk("un nom court ne suit plus la configuration (« S1 » reste « S1 » en C1) : le mot du cas et celui de la pièce le disent",
    e_c["cas"][0]["nom"] == "S1" and re.search(r'data-sd-mot="piece"[^>]*>Recouvrement C1</button>', S.resultat(e_c)["donnees"]) is not None,
    re.search(r'data-sd-mot="piece"[^>]*>[^<]*', S.resultat(e_c)["donnees"]))
e_x = console()
S.modifier(e_x, ["efforts", "V"], "600")
CMPX = re.findall(r'<b>Critère</b><div>(.*?)</div>', S.resultat(e_x)["resultat"])
chk("un cordon dépassé s'écrit « > », jamais « ≤ »", CMPX and all("&gt;" in x and "≤" not in x for x in CMPX), CMPX)

# ---- lot A, deuxième passe : la vue Méthode = le calcul (S1), l'hypothèse d'épaisseur (S3), la gorge de pleine résistance (S9)
from acier import materiaux as MA  # noqa: E402
from acier.bibliotheques import DB as DB_, find as find_  # noqa: E402
from acier.soudures import methode as MT_  # noqa: E402


def ctl_vue_methode() -> bool:
    """S1 : la vue « Méthode » de l'écran écrit l'équivalent Eurocode de la règle du bureau tel que l'écran le CALCULE
    ailleurs (``criteres.k_equivalent_eurocode`` avec la f_u de la table, 3 ≤ t ≤ 100 mm) : 138,6 / 148,5 / 160,8 N/mm²,
    et la marge 1 − 98,1/τ en S235 et S355 — plus les nombres du tableau 3.1 de l'EN (155,8 ; 174,5 ; 43 %)."""
    v = html.unescape(S.SR._vue_methode())
    tau = {n: K.k_equivalent_eurocode(MA.fu(n, 10.0), find_(DB_["aciers"], n)["bw"])["tau_N_mm2"] for n in ("S235", "S275", "S355")}
    fr = lambda x: f"{x:.1f}".replace(".", ",")  # noqa: E731
    m = {n: f"{(1 - K.tau_adm_bureau(K.K_BUREAU) / tau[n]) * 100:.0f} %" for n in ("S235", "S355")}
    return (f"{fr(tau['S235'])} N/mm² pour le S235" in v and f"{fr(tau['S275'])} pour le S275, {fr(tau['S355'])} pour le S355" in v
            and f"plus sûre de {m['S235']} ; sur du S355, de {m['S355']}" in v and "174,5" not in v and "155,8" not in v)


def ctl_oracle_methode() -> bool:
    """L'oracle de ``ctl_vue_methode`` lui-même, en ABSOLU (un contrôle séparé) : 470/(√3·0,9·1,25)/1,5 = 160,8 N/mm² en S355
    (f_u du tableau 3.3 ANB), marge 1 − 98,1/160,8 = 39 % ; 360/(√3·0,8·1,25)/1,5 = 138,6 en S235."""
    tau = {n: K.k_equivalent_eurocode(MA.fu(n, 10.0), find_(DB_["aciers"], n)["bw"])["tau_N_mm2"] for n in ("S235", "S355")}
    return (f"{tau['S355']:.1f}" == "160.8" and f"{tau['S235']:.1f}" == "138.6"
            and f"{(1 - K.tau_adm_bureau(K.K_BUREAU) / tau['S355']) * 100:.0f}" == "39")


def source_methode_mutee(avant: str, apres: str):
    """acier/soudures/methode.py rechargé depuis SA SOURCE après UN remplacement (mutation de SOURCE : le calcul des
    nombres de la vue Méthode) ; « avant » doit y figurer une fois, sinon la mutation est périmée et la suite s'arrête."""
    with open(MT_.__file__, encoding="utf-8") as f:
        src = f.read()
    if src.count(avant) != 1:
        raise AssertionError(f"mutation périmée : « {avant} » ({src.count(avant)} fois dans methode.py)")
    m = types.ModuleType("acier.soudures.methode")
    m.__package__, m.__file__ = "acier.soudures", MT_.__file__
    exec(compile(src.replace(avant, apres), MT_.__file__, "exec"), m.__dict__)
    return m


def ctl_hypothese_ecran() -> bool:
    """S3 : l'aide des aciers et les hypothèses de la fenêtre de calcul disent l'épaisseur supposée d'un support « plat »."""
    c = cas_fixe("C3", poteau="plat")["cas"][0]
    ac, _ = S.SM.acier_du_cas(c)
    hyp = "pièce A (plat support) : épaisseur non saisie, prise égale à t = 10 mm"
    c0 = cas_fixe("C3")["cas"][0]
    return (hyp in html.unescape(S.SM.texte_aciers(ac)) and any(hyp in html.unescape(h) for h in S.SR._hypotheses(ET.verifier(c)))
            and "plat support" not in S.SM.texte_aciers(S.SM.acier_du_cas(c0)[0]))


def ctl_gorge_ecran() -> bool:
    """S9 : la gorge de pleine résistance de l'âme d'un HEB 300 S235 (t_w 11 mm → f_y 235) sur platine, quand la pièce
    est vérifiée à 225 (le profilé lu à 19 mm) : a ≥ 0,46·t = 5,1 mm (directionnelle), et l'écran dit la f_y retenue."""
    c = cas_fixe("C5", profil="HEB 300", jonction_semelles="pleine", jonction_ame="pleine")["cas"][0]
    t = html.unescape(re.sub("<[^>]+>", "", S.SM.texte_pleine(c, 11.0)))
    return ("fy = 225 N/mm² (pièce B, S235 de 19 mm" in t and "(fy = 235 N/mm² de la paroi rapportée, S235 de 11 mm : t ≤ 16 mm, tableau 3.3 ANB)" in t
            and "a ≥ 0,46·t = 5,1 mm (directionnelle)" in t)


chk("S1 · vue Méthode = le calcul : 138,6 / 148,5 / 160,8 N/mm² et les marges 29 % et 39 % (f_u de la table)", ctl_vue_methode())
chk("S1 · l'oracle en absolu : 160,8 N/mm² et 39 % en S355, 138,6 en S235 (f_u du tableau 3.3 ANB)", ctl_oracle_methode())
chk("S3 · l'épaisseur supposée du plat support dite dans l'aide des aciers et dans les hypothèses du calcul", ctl_hypothese_ecran())
chk("S9 · la gorge de pleine résistance de l'âme d'un HEB 300 à SA f_y (235, t_w 11 mm) : 5,1 mm, et l'écran la dit", ctl_gorge_ecran())
# (E4, troisième passe) une mutation de SOURCE : le calcul des nombres de la vue Méthode (methode.equivalent) reprend la f_u
# du tableau 3.1 de l'EN ; l'oracle, lui, n'est pas muté — c'est le CONTRÔLE qui rougit (l'oracle reste vert)
with mutant(S.SR, "MT", source_methode_mutee("MA.fu(nuance, T_FU)", '{"S235": 360.0, "S275": 430.0, "S355": 510.0}[nuance]')):
    rouge_vue, oracle_vert = not ctl_vue_methode(), ctl_oracle_methode()
chk("mutation de source « methode.equivalent à la f_u du tableau 3.1 de l'EN » (la vue redonne 155,8 et 174,5) : le contrôle de "
    "la vue Méthode rougit, l'oracle reste vert", rouge_vue and oracle_vert and ctl_vue_methode())
with mutant(ET, "texte_hypothese", lambda ac: None):
    chk("mutation « hypothèse d'épaisseur tue » : le contrôle de l'écran rougit", not ctl_hypothese_ecran())
with mutant(ET, "fy_paroi_rapportee", lambda ac, t: ac["fy_min"]):
    chk("mutation « gorge à la f_y la plus faible » (le défaut d'avant) : le contrôle de l'écran rougit", not ctl_gorge_ecran())

# ====================================================================== H. les repères internes de la vue Méthode (lot DH, K2.6)
# (décision du bureau du 17/12/2026 : on retire les repères internes, pas le sens) La vue « Méthode et sources » de l'écran
# est lue par les motifs du JUGE COMMUN des notes — tests/outils_notes/juge_sans_taux.regle, IMPORTÉ, jamais recopié :
# « l'outil », « l'application », « P-n », « module » suivi d'un nom, un chemin de fichier, une cellule de classeur,
# « de le » devant un nom —, et « (V1) », la version d'avant du moteur. Avant : « l'outil vérifie la pièce élastiquement »,
# « Ce que l'outil ne fait pas (V1) », « à vérifier dans leur propre module ».
sys.path.insert(0, os.path.join(RACINE, "tests"))
from acier.soudures import methode as MT_K26  # noqa: E402
from outils_notes import juge_sans_taux as JST  # noqa: E402


def reperes_methode(vue: str):
    """Les repères internes du texte VISIBLE de la vue Méthode, ligne à ligne : [(motif, ligne)]."""
    texte = html.unescape(re.sub(r"<[^>]+>", "\n", vue))
    out = []
    for ligne in (x.strip() for x in texte.split("\n")):
        if ligne:
            out += [(m, ligne[:90]) for m in JST.regle(ligne) + (["version d'avant « (V1) »"] if "(V1)" in ligne else [])]
    return out


_vm = S.SR._vue_methode()
chk("K2.6 · la vue « Méthode et sources » ne porte aucun repère interne (les motifs du juge commun des notes, « (V1) ») : "
    "« la pièce est vérifiée élastiquement », « Ce que la vérification ne couvre pas », « à vérifier par ailleurs »",
    not reperes_methode(_vm) and all(t in html.unescape(_vm) for t in ("la pièce est vérifiée élastiquement",
                                                                       "Ce que la vérification ne couvre pas", "à vérifier par ailleurs")),
    reperes_methode(_vm))
_sections_l_outil = copy.deepcopy(MT_K26.SECTIONS)
for _sec in _sections_l_outil:
    _sec["paragraphes"] = [p.replace("la pièce est vérifiée élastiquement", "l'outil vérifie la pièce élastiquement") for p in _sec["paragraphes"]]
with mutant(MT_K26, "SECTIONS", _sections_l_outil):
    chk("mutation « l'outil vérifie la pièce élastiquement » remis dans la vue Méthode : le contrôle K2.6 rougit",
        any(m == "repère interne « l'outil »" for m, _l in reperes_methode(S.SR._vue_methode())), reperes_methode(S.SR._vue_methode()))

conclure(chk, GEL, 300)      # (28/12/2026 : 305 empreintes au premier jour, 304 depuis le retrait de l'import d'un ancien fichier)
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
