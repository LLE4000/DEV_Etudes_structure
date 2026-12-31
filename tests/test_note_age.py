# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Maturité du béton » (api_web/note_age.py), 30/12/2026, vérifiée en Python ordinaire sur des notes
faites par les fonctions de l'écran — le coulage neuf, deux objectifs datés, la météo, un relevé et son essai, un essai qui
cale la courbe, le gel, une cible hors d'atteinte, six objectifs aux noms longs, sept coulages :

- PARITÉ avec le moteur (``beton/maturite/moteur.calculer``), coulage par coulage, dans le texte du PDF (pdftotext) : la garde,
  les objectifs, leurs verdicts et les avertissements en toutes lettres, le résultat de chaque formule, le panneau, le gel,
  l'essai, les valeurs jour par jour LIGNE PAR LIGNE, en gras au jour où un objectif est atteint ; le récapitulatif ;
- un objectif daté se juge par sa comparaison : aucun « % » que celui d'une cible ou d'un message du moteur ;
- rien ne sort de la page, aucun texte de dessin sous 6 pt ;
- les refus, l'identification et le nom du fichier par le routeur ;
- COMME DANS LE NAVIGATEUR (tests/note_cas_outils.py) : la même note, avec les seuls fichiers et polices du paquet, sans numpy ;
- MUTATIONS : chacune fait rougir la parité.

    /usr/bin/python3.12 tests/test_note_age.py
"""
import base64
import copy
import datetime as dt
import json
import os
import re
import sys

import pymupdf

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RACINE, os.path.join(RACINE, "tests"), os.path.join(RACINE, "site", "web")]

import constantes_site as K  # noqa: E402
import mutations as MU  # noqa: E402
import note_cas_outils as O  # noqa: E402
from api_web import age as A  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import dessin_age as DA  # noqa: E402
from api_web import note_age as NA  # noqa: E402
from api_web import routeur as R  # noqa: E402
from beton.maturite import moteur as MO  # noqa: E402
from ndc_pdf import figures as FI  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "FAUX ") + nom + ("" if cond else f"  |  {str(info)[:400]}"))


# ---------------------------------------------------------------- les notes d'essai
def _obj(nom, age=None, **ch) -> dict:
    return dict(A.EN.nouvel_objectif(nom), age=age, **ch)


def _note(etat: dict, temperature=None, **ch) -> dict:
    etat["coulages"][0].update(ch)
    etat["coulages"][0]["temperature"].update(temperature or {})
    return A.normaliser(etat)


# le jour et l'heure d'une récupération de la météo, figés : ils entrent dans l'état d'une note, donc dans le nom que le corpus lui donne
A.aujourdhui, A.maintenant = (lambda: dt.date(2026, 11, 7)), (lambda: "2026-11-07T10:30")
_ns: dict = {}
exec(K.NOTES_RELEVE["age"], _ns)
TROIS = _ns["etat"]
ESSAI = {"actif": True, "age": 3.0, "eprouvette": "cube", "mpa": 18.0, "caler": False}
ETATS = {
    "le coulage neuf": A.nouvel_etat(),
    "deux objectifs datés": _note(A.nouvel_etat(), nom="Dalle R+2", date="2026-11-02", heure=16, objectifs=[_obj("Décoffrage", 3.0), _obj("Précontrainte", 7.0, mode="mpa", mpa=25.0, base="fcm")]),
    "la météo": A._etat_meteo(True),
    "le détail horaire": A._etat_meteo(True),
    "un relevé et son essai": _note(A._etat_releve(), essai=ESSAI, objectifs=[_obj("Décoffrage"), _obj("Désétaiement", 21.0, pct=85.0)]),
    "un essai qui cale": _note(A._etat_releve(), essai=dict(ESSAI, eprouvette="cylindre", mpa=9.0, caler=True)),
    "le gel": _note(A.nouvel_etat(), temperature={"T": -2.0}, date="2026-01-12"),
    "hors d'atteinte": _note(A.nouvel_etat(), objectifs=[_obj("Mise en charge", mode="mpa", mpa=45.0)]),
    "jamais": _note(A.nouvel_etat(), temperature={"T": -20.0}),
    "six objectifs": _note(A._etat_meteo(True), nom=("Voile de cave côté rue, entre les axes 1 et 12, premier plot du coulage de novembre")[:80], essai=dict(ESSAI, mpa=6.0),
                           objectifs=[_obj((f"Objectif {i}, un nom bien long, vraiment long")[:40], float(3 * i + 2), pct=30.0 + 10 * i) for i in range(6)]),
    "trois coulages": TROIS,
}
A.modifier(ETATS["le détail horaire"], ["temperature", "meteo_horaire"], A._meteo_exemple(horaire=True))
ETATS["sept coulages"] = A.normaliser({"version": 2, "actif": 0, "coulages": [dict(copy.deepcopy(ETATS[k]["coulages"][0]), nom=f"Coulage du plot {i + 1}")
                                                                             for i, k in enumerate(list(ETATS)[:7])]})
INFOS = {"nom": "Voiles « R+1 » & dalles", "chantier": "Résidence d'été — bât. n° 3", "indice": "C", "date": "03/04/2026"}
CALCULS = {k: [MO.calculer(A._moteur(c)) for c in e["coulages"]] for k, e in ETATS.items()}


# ---------------------------------------------------------------- ce que la planche d'un coulage doit porter
def serre(t: str) -> str:
    """Un texte sans ses blancs, ses parenthèses ni l'écriture de ses indices : une formule composée dessine les siennes."""
    return re.sub(r"[\s_{}()]", "", O.norm(t))


def _j(t, o=None) -> str:
    return A._jplus(t) if t is not None else ("jamais" if o["atteignable"] else "non atteignable")


def attendus(c: dict, r: dict) -> list:
    m, sy, tm, g, x = r["materiau"], r["synthese"], r["temps"], r["gel"], r["essai"]
    A._annee(r)
    out = []
    for o in r["objectifs"]:
        base = "f_ck" if o["base"] == "fck" else "f_cm"
        li = f"{A._cible_o(o)}" + (f" ({A._pct_saisi(o['pct'])} % de f_ck)" if o["mode"] == "pct" else "") + f"{base}(t)" + A._jours(o["t_T"], 2) + _j(o["t"], o)
        li += (A._instant(o["instant"]) or "—") if tm["date"] else ""
        out += [o["nom"], li + (_j(o["prudent"]["t"], o) if sy["prudent_distinct"] else "")]
        if o["age_prevu"] is not None:
            quand = f" ({A._instant(o['instant_prevu'], 'à')})" if o["instant_prevu"] else ""
            signe = "≥" if o["f_prevu"] >= o["cible"] else "<"
            bande = f"{o['nom']} à {A._jplus(o['age_prevu'], True)}{quand} : {base} = {NA._f_prevu(o, o['f_prevu'])} {signe} {A._cible_o(o)}"
            if o["etat"] == "attention":
                bande += f" ; avec {DA.marge_txt(r['temperature']['marge'])} °C de moins, {NA._f_prevu(o, o['f_prevu_prudent'])}"
            out += [bande, f"atteint à {_j(o['t'])}" if o["t"] is not None else ("jamais atteint" if o["atteignable"] else "non atteignable")]
    out += [a["message"] for a in r["avertissements"]]
    formules = [(m["formules"], None), (g["formules"], None)] + [(o["formules"], o) for o in r["objectifs"]] + ([(x["formules"], None)] if x else [])
    for fs, o in formules:
        for f in fs:
            if f["cle"] == "ecart" or (o and (f["cle"] in ("fcm", "taux") or (o["prudent"]["t"] == o["t"] and f["symbole"].endswith(MO.SYM_PRUDENT)))):
                continue
            e = A._fx(f, A._repris(f, fs))
            out.append("=" + e["res"] if len(e["parts"]) > 2 else e["parts"][0] + "=" + e["parts"][1])
    out += [f"Classe {m['classe']}", f"Caractéristique f_ck {C.fr(m['fck'], 0)} MPa", f"Moyenne f_cm {C.fr(m['fcm'], 0)} MPa", f"{'Calé sur l\'essai' if m['cale'] else 'Coefficient'} s {C.nb(m['s'], 3)}",
            f"Fin du bétonnage {(A._date_fr(tm['date']) + ' à ') if tm['date'] else ''}{tm['heure']} h", f"Loi k(T) {m['loi']['libelle']}", NA.ESTIMATION, "Non couvert : " + MO.NON_COUVERT[0].split(" (")[0]]
    out += [f"Moyenne {C.fr(sy['T_moy'], 1)} °C", A._origine_temperatures(r)[1]] if r["temperature"]["source"] == "releve" else [f"Température constante {A._t_jour(r['temperature']['T'], 'constante')} °C"]
    out += [f"Variante prudente − {DA.marge_txt(r['temperature']['marge'])} °C"] if sy["prudent_distinct"] else []
    jour = "aucun" if g["premier_jour"] is None else f"{A._date_fr(g['date']) if g['date'] else 'jour ' + str(g['premier_jour'])} ({A._deg_nomme(g['T'], g['T_saisi'])})"
    out.append("Premier jour de gel" + ("" if r["temperature"]["source"] != "releve" else " (minimale horaire)" if g["base"] == "minimale" else " (moyenne du jour)") + jour)
    out += [f"{'Cube de 150 mm' if x['eprouvette'] == 'cube' else 'Cylindre'} à {A._jplus(x['age'], True)} {C.saisie(x['mpa'], 1)} MPa"] if x else []
    for li in r["tableau"]["lignes"]:
        t = str(li["jour"]) + (A._date_fr(li["date"], False) if tm["date"] else "")
        if r["temperature"]["source"] == "releve":
            t += A._t_jour(li["T"], li["source"]) + A.MOTS_SOURCE[li["source"]] + (A._fr(li["T_min_h"]) if r["tableau"]["horaire"] else "") + C.fr(li["k"], 3)
        out.append(t + C.fr(li["t_T"], 2) + C.fr(li["beta"], 3) + C.fr(li["fcm"], 1) + C.fr(li["fck"], 1))
    return [serre(t) for t in out]


def ecarts(etat: dict, rs: list, octets: bytes) -> list:
    """Ce qui manque, ou ce qui n'a rien à y faire, dans le PDF d'une note."""
    brut = O.pages(octets, brut=True)
    tx = [serre(t) for t in brut]
    titres = [serre(f"{c.get('nom') or f'Coulage {i + 1}'} — {r['materiau']['classe']} · {A._dur_court(r['materiau'])}") for i, (c, r) in enumerate(zip(etat["coulages"], rs))]
    n_garde = next(i for i, t in enumerate(tx) if "indiceC" in t)
    debuts, out = [], []
    for titre in titres:
        i = next((i for i in range(debuts[-1] + 1 if debuts else n_garde, len(tx)) if titre in tx[i] and titre + "suite" not in tx[i]), None)
        if i is None:
            return out + [f"planche absente : {titre}"]
        debuts.append(i)
    garde = "".join(tx[:n_garde])
    for i, (c, r, titre) in enumerate(zip(etat["coulages"], rs, titres)):
        fin = debuts[i + 1] if i + 1 < len(debuts) else len(tx)
        t = "".join(tx[debuts[i]:fin])
        out += [f"{titre} : « {x} » absent" for x in attendus(c, r) if x not in t]
        if any(titre + "suite" not in x for x in tx[debuts[i] + 1:fin]):
            out.append(f"{titre} : une page de suite ne le dit pas")
        o = r["objectifs"][r["resume"]["objectif"]] if r["resume"]["date"] else r["objectifs"][0]
        tete = serre(f"{o['nom']} : {_j(o['t'], o)}")
        etat_ = serre({"ok": "VÉRIFIÉ", "attention": "À LA LIMITE", "nok": "NON VÉRIFIÉ"}[r["resume"]["etat"]]) if r["resume"]["date"] else ""
        if tete not in garde or tete not in tx[debuts[i]] or f"page{debuts[i] + 1}" not in garde or etat_ not in tx[debuts[i]] or (not etat_ and "VÉRIFIÉ" in t):
            out.append(f"garde ou en-tête : « {tete} », « {etat_} », page {debuts[i] + 1}")
    if len(rs) > 1:
        A._ANNEE[0] = None
        t = "".join(tx[n_garde:debuts[0]])
        lignes = [f"Récapitulatif — {len(rs)} coulages"]
        for c, r in zip(etat["coulages"], rs):
            for o in r["objectifs"]:
                d = o["age_prevu"] is not None
                lignes.append(f"{o['nom']} {A._cible_o(o)} {_j(o['t'], o)} {A._instant(o['instant']) or '—'} "
                              + (f"{A._jplus(o['age_prevu'], True)} {NA._f_prevu(o, o['f_prevu'])} {NA.ETATS[o['etat']]}" if d else "— —"))
        out += [f"récapitulatif : « {serre(x)} » absent" for x in lignes if serre(x) not in t]
    permis = {serre(f"{A._pct_saisi(o['pct'])} %") for r in rs for o in r["objectifs"]} | {x for r in rs for a in r["avertissements"] for x in re.findall(r"[\d,]+%", serre(a["message"]))}
    return out + [f"« {x} » : un pourcentage qui n'est pas celui d'une cible" for x in re.findall(r"(?<![\d,])[\d,]+%", "".join(tx)) if x not in permis]


def en_gras(doc) -> list:
    """Les lignes en gras du tableau jour par jour : leur texte."""
    out, dedans = [], False
    for p in doc:
        for b in p.get_text("dict")["blocks"]:
            for li in b.get("lines", ()):
                for s in li["spans"]:
                    dedans = dedans or "Valeurs jour par jour" in s["text"]
                    if dedans and "Bold" in s["font"] and re.fullmatch(r"\d+", s["text"].strip()) and s["size"] < 7.0:
                        out.append(int(s["text"]))
    return sorted(out)


# ---------------------------------------------------------------- 1. chaque note : la parité, la page, les dessins
PDFS = {k: NA.pdf(copy.deepcopy(e), INFOS) for k, e in ETATS.items()}
PAGES = {k: pymupdf.open(stream=o) for k, o in PDFS.items()}
for k, etat in ETATS.items():
    faux = ecarts(etat, CALCULS[k], PDFS[k])
    chk(f"{k} ({PAGES[k].page_count} pages) : la garde, les objectifs, les formules, le panneau et les jours sont ceux du moteur", not faux, faux[:4])
    dehors = [(i + 1, w[4]) for i, p in enumerate(PAGES[k]) for w in p.get_text("words") if w[0] < 14 or w[1] < 14 or w[2] > p.rect.width - 14 or w[3] > p.rect.height - 14]
    chk(f"{k} : aucun mot dans la marge de la page", not dehors, dehors[:4])
seuls = [k for k in ETATS if len(CALCULS[k]) == 1]
gras = {k: (en_gras(PAGES[k]), sorted({li["jour"] for li in CALCULS[k][0]["tableau"]["lignes"] for o in CALCULS[k][0]["objectifs"]
                                      if o["t"] is not None and li["debut"] < o["t"] <= li["fin"] + 1e-12})) for k in seuls}
chk("le tableau met en gras les jours où un objectif est atteint, et eux seuls", all(a == b for a, b in gras.values()) and gras["le coulage neuf"][0] == [11], gras)
tailles = {k: min(FI.texte_mini(DA.courbe("note", r, DA.LARGEUR_ETROITE), NA.S.coupe_w, None) for r in rs) for k, rs in CALCULS.items()}
tailles["les températures"] = min(FI.texte_mini(DA.temperatures("note", r, DA.LARGEUR_DEBOUT, NA.H_TEMPERATURES), NA.LARGE, None)
                                  for rs in CALCULS.values() for r in rs if r["temperature"]["source"] == "releve")
chk("aucun texte de dessin sous 6 pt une fois imprimé", all(t >= 6.0 for t in tailles.values()), tailles)
boites = [tuple(map(float, m)) for m in re.findall(r'<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" rx="5"', DA.courbe("note", CALCULS["six objectifs"][0], DA.LARGEUR_ETROITE))]
chk("six objectifs aux noms longs : leurs étiquettes et celle de l'essai ne se chevauchent pas sur la courbe",
    len(boites) == 7 and not any(a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3] for i, a in enumerate(boites) for b in boites[i + 1:]), boites)
chk("un coulage à température constante tient sur UNE planche ; trois coulages : la garde, le récapitulatif, puis les planches",
    PAGES["le coulage neuf"].page_count == 2 and "Récapitulatif — 3 coulages" in PAGES["trois coulages"][1].get_text(), PAGES["le coulage neuf"].page_count)

# ---------------------------------------------------------------- 2. le routeur, les refus
q = {"module": "age", "action": "telecharger", "etat": TROIS, "quoi": "note_pdf", "infos": INFOS}
rep = json.loads(R.traiter(json.dumps(q)))
chk("le routeur rend la note entière, sous le nom de la note du site, au texte de celle faite ici", rep.get("ok") and rep["fichier"]["type"] == "application/pdf"
    and rep["fichier"]["nom"] == C.nom_fichier(f"Note de calcul - {INFOS['nom']}", "pdf")
    and O.pages(base64.b64decode(rep["fichier"]["base64"])) == O.pages(PDFS["trois coulages"]), rep.get("erreur") or rep.get("fichier", {}).get("nom"))
g = serre(O.pages(PDFS["trois coulages"], brut=True)[0])
chk("la garde porte le chantier, la note, la date et l'indice", all(serre(x) in g for x in (INFOS["chantier"], INFOS["nom"], "03/04/2026", "INDICE C", NA.TITRE_NOTE)), g[:300])
try:
    refus = NA.pdf({"version": 2, "coulages": [], "actif": 0}, INFOS)[:5]
except ValueError as e:
    refus = str(e)
chk("une note sans coulage est refusée en clair ; un autre fichier demandé : None", "aucun coulage" in str(refus) and A.telecharger(TROIS, "autre", INFOS) is None, refus)

# ---------------------------------------------------------------- 3. les erreurs volontaires
for nom, cas, fonction, ancien, nouveau in (
        ("un coulage oublié", "trois coulages", "sections", "enumerate(zip(coulages, rs))]", "enumerate(zip(coulages, rs[:-1]))]"),
        ("l'échéance prise sur la variante prudente", "la météo", "_objectifs", '("num", _atteint(o, o["t"]), True)', '("num", _atteint(o, o["prudent"]["t"]), True)'),
        ("une comparaison toujours tenue", "la météo", "_bande", "'≥' if o['f_prevu'] >= o['cible'] else '<'", "'≥'"),
        ("les avertissements tus", "le gel", "_objectifs", 'if a["niveau"] in AVERTIS]', "if False]"),
        ("le premier jour de gel tu", "le gel", "_gel", 'if g["premier_jour"] is not None:', "if False:"),
        ("un jour sauté dans le tableau", "le coulage neuf", "_jour_par_jour", 'for li in tb["lignes"]]', 'for li in tb["lignes"][1:]]'),
        ("l'état d'un objectif daté tu", "deux objectifs datés", "_planche", 'if r["resume"]["date"] else ""', 'if False else ""'),
        ("la résistance prévue du récapitulatif prise à la variante prudente", "trois coulages", "_recapitulatif", '_f_prevu(o, o["f_prevu"])', '_f_prevu(o, o["f_prevu_prudent"])')):
    with MU.muter(NA, fonction, ancien, nouveau):
        faux = ecarts(ETATS[cas], CALCULS[cas], NA.pdf(copy.deepcopy(ETATS[cas]), INFOS))
    chk(f"mutation « {nom} » : la parité rougit", faux != [])

# ---------------------------------------------------------------- 4. comme dans le navigateur
nav = [ETATS["six objectifs"], TROIS]
s = O.sonde("age", nav, INFOS, liste="coulages")
chk("navigateur : la note se fait sans fontTools ni accélérateurs C, avec les seules polices du paquet, au texte de CPython",
    "erreur" not in s and not s["fonttools"] and not s["rl_accel"] and [O.pages(o) for o in s["sorties"]] == [O.pages(NA.pdf(copy.deepcopy(x), INFOS)) for x in nav]
    and set(s["polices"]) <= set(K.NOTE_POLICES), s.get("erreur"))
hors = [f for f in s.get("note", ["?"]) if not f.startswith(("ndc_pdf/", "site/note_pdf/")) and f.split("/")[0] not in K.PAQUETS_ENTIERS]
chk("navigateur : elle ne charge ni numpy, ni un fichier hors des deux paquets", not s.get("numpy", True) and not hors, hors)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
