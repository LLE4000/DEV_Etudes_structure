# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Taux d'armature » (api_web/note_taux.py), 30/12/2026, vérifiée en Python ordinaire sur des notes
faites par les fonctions de l'écran — la poutre neuve, deux talons, trois poutres (la note du relevé du paquet), une poutre
sans étriers, une sans acier, une très chargée, vingt poutres, un nom de soixante lettres :

- PARITÉ avec le moteur (``beton/taux/moteur.calculer``), poutre par poutre, dans le texte du PDF (pdftotext) : la garde (une
  ligne par poutre, son taux, sa page), le bordereau, les masses par diamètre et les zones LIGNE PAR LIGNE, le résultat de
  chaque formule, le panneau, les avertissements en toutes lettres, la provenance ; le récapitulatif dès deux poutres ;
- un QUANTITATIF : ni verdict, ni « % » hors de la majoration ;
- rien ne sort de la page, aucun texte de dessin sous 6 pt, même sur la poutre la plus chargée ;
- les refus, l'identification et le nom du fichier par le routeur ;
- COMME DANS LE NAVIGATEUR (tests/note_cas_outils.py) : la même note, avec les seuls fichiers et polices du paquet, sans numpy ;
- MUTATIONS : chacune fait rougir la parité.

    /usr/bin/python3.12 tests/test_note_taux.py
"""
import base64
import copy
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
from api_web import commun as C  # noqa: E402
from api_web import dessin_taux as DT  # noqa: E402
from api_web import note_taux as NT  # noqa: E402
from api_web import routeur as R  # noqa: E402
from api_web import taux as T  # noqa: E402
from beton.taux import moteur as MO  # noqa: E402
from ndc_pdf import figures as FI  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "FAUX ") + nom + ("" if cond else f"  |  {str(info)[:400]}"))


# ---------------------------------------------------------------- les notes d'essai
def _chargee() -> dict:
    """Quatre zones de types différents, onze lignes de barres : quatre coupes qui ne tiennent pas ensemble dans le panneau."""
    p = T._note(nom="Chargée", forme="deux_talons", **T._TALONS, **T._RICHE)["poutres"][0]
    p.update(L=12.0, types_etriers=[dict(copy.deepcopy(p["types_etriers"][0]), nom=f"E{i + 1}") for i in range(4)],
             zones=[dict(p["zones"][0], de=3.0 * i, a=3.0 * i + 3.0, s=10.0 + 5 * i, type=f"E{i + 1}") for i in range(4)],
             barres=p["barres"] + [dict(p["barres"][0], famille=("sup", "inf")[k % 2], lit=2 + k // 2, n=2, d=(12, 16, 20)[k % 3]) for k in range(4)])
    return p


_ns: dict = {}
exec(K.NOTES_RELEVE["taux"], _ns)
TROIS = _ns["etat"]
_une = lambda **ch: T.normaliser(T._note(**ch))                       # noqa: E731
ETATS = {
    "la poutre neuve": T.nouvel_etat(),
    "deux talons": _une(nom="V1", forme="deux_talons", **T._TALONS, **T._RICHE),
    "trois poutres": TROIS,
    "sans étriers": _une(nom="Longrine", zones=[]),
    "sans acier": _une(nom="Semelle", barres=[], zones=[]),
    "très chargée": T.normaliser({"version": 2, "actif": 0, "poutres": [_chargee()]}),
    "vingt poutres": T.normaliser({"version": 2, "actif": 0, "poutres": [dict(copy.deepcopy(TROIS["poutres"][i % 3]), nom=f"Poutre {i + 1}") for i in range(20)]}),
    "un nom de soixante lettres": _une(nom=("Poutre de rive du niveau +2, façade nord, entre les axes B et C " * 2)[:60], forme="deux_talons", **T._TALONS, **T._RICHE),
}
INFOS = {"nom": "Poutres « R+1 » & longrines", "chantier": "Résidence d'été — bât. n° 3", "indice": "C", "date": "03/04/2026"}
CALCULS = {k: [MO.calculer(p) for p in e["poutres"]] for k, e in ETATS.items()}


# ---------------------------------------------------------------- ce que la planche d'une poutre doit porter
def _rangs(xs) -> str:
    return NT._reperes(xs)


def attendus(p: dict, r: dict) -> list:
    t = r["totaux"]
    n = O.norm
    out = [f"{NT.TITRE} {C.fr(t['taux_majore'], 1)} kg/m³"]
    out += [f"{x['repere']} {x['designation']} {x['position']} {x['d']} {C.fr(x['n'], 0)} {C.fr(x['l_unitaire'], 3)} {C.fr(x['l_totale'], 2)} "
            f"{C.fr(x['masse'], 2)}" for x in r["reperes"]] or ["Aucun acier."]
    if r["diametres"]:
        out += [f"{d['d']} {_rangs(d['reperes'])} {C.fr(d['longueur'], 2)} {C.fr(d['masse_lineique'], 3)} {C.fr(d['masse'], 2)}" for d in r["diametres"]]
        out += [f"Total {C.fr(t['masse'], 2)}", f"Majoration {C.nb(t['majoration'])} % {C.fr(t['supplement'], 2)}", f"Total majoré {C.fr(t['masse_majoree'], 2)}"]
    if r["zones"]:
        out += [f"{z['nom']} {z['type']} {T._x(z['de'])} {T._x(z['a'])} {T._cm(z['s'])} {T._v(z['quotient'])} {z['n']}" for z in r["zones"]]
        out += [f"Total {sum(z['n'] for z in r['zones'])}"]
    formules = r["beton"]["formules"] + [f for f in t["formules"] if f["cle"] in ("taux", "kg_m")]
    for x in r["reperes"]:
        formules += [f for f in x["formules"] if f["cle"].startswith("contour_") or f["cle"] in ("l_droite", "l_etrier")
                     or (f["cle"] in ("l_unitaire", "n_rec") and x["sorte"] == "barre" and x["l_unitaire"] != next(g["resultat"] for g in x["formules"] if g["cle"] == "l_droite"))]
    out += ["= " + T._fx(f)["res"] for f in formules]
    out += [f"Section b × h {C.nb(p['b'])} × {C.nb(p['h'])} cm", f"Longueur L {C.metres(p['L'])} m", f"Enrobage c {C.nb(p['enrobage'])} cm",
            f"Chutes, ligatures {C.nb(p['majoration'])} %", f"Acier ρs {C.saisie(p['rho_acier'])} kg/m³", f"Béton ρc {C.saisie(p['rho_beton'])} kg/m³"]
    out += [a["message"] for a in r["avertissements"]] + [x for x in (T._origine_txt(p)[1:], T._majoration_txt(p), T._retour_txt(p)) if x]
    return [n(x) for x in out]


def ecarts(etat: dict, rs: list, octets: bytes) -> list:
    """Ce qui manque, ou ce qui n'a rien à y faire, dans le PDF d'une note."""
    tx = [O.norm(t) for t in O.pages(octets, brut=True)]
    noms = [p.get("nom") or f"Poutre {i + 1}" for i, p in enumerate(etat["poutres"])]
    titres = [O.norm(f"{nom} — {T._dims(p)}") for nom, p in zip(noms, etat["poutres"])]
    n_garde = next(i for i, t in enumerate(tx) if "indice C" in t)
    debuts, out = [], []
    for titre in titres:
        i = next((i for i in range(debuts[-1] + 1 if debuts else n_garde, len(tx)) if titre in tx[i] and titre + " (suite)" not in tx[i]), None)
        if i is None:
            return out + [f"planche absente : {titre}"]
        debuts.append(i)
    garde = " ".join(tx[:n_garde])
    for i, (p, r, titre) in enumerate(zip(etat["poutres"], rs, titres)):
        fin = debuts[i + 1] if i + 1 < len(debuts) else len(tx)
        t = " ".join(tx[debuts[i]:fin])
        out += [f"{titre} : « {x} » absent" for x in attendus(p, r) if x not in t]
        if any(titre + " (suite)" not in x for x in tx[debuts[i] + 1:fin]):
            out.append(f"{titre} : une page de suite ne le dit pas")
        ligne = f"{titre} {NT.TITRE} {O.norm(C.fr(r['totaux']['taux_majore'], 1))} kg/m³"
        if ligne not in garde or f"page {debuts[i] + 1}" not in garde:
            out.append(f"garde : « {ligne} », page {debuts[i] + 1}")
    if len(rs) > 1:
        s = MO.synthese_note(rs)
        t = " ".join(tx[n_garde:debuts[0]])
        lignes = [f"{nom} {C.nb(p['b'])} × {C.nb(p['h'])} {C.metres(p['L'])} {C.fr(r['beton']['volume'], 3)} {C.fr(r['totaux']['masse_majoree'], 1)} "
                  f"{C.fr(r['totaux']['kg_m_majore'], 1)} {C.fr(r['totaux']['taux_majore'], 1)}" for nom, p, r in zip(noms, etat["poutres"], rs)]
        lignes += [f"Récapitulatif — {s['n']} poutres", f"Longueur {C.metres(s['longueur'])} m", f"Volume {C.fr(s['volume'], 3)} m³",
                   f"Sans majoration {C.fr(s['masse'], 1)} kg", f"Majoré {C.fr(s['masse_majoree'], 1)} kg", f"{NT.TITRE} {C.fr(s['taux_majore'], 1)} kg/m³"]
        out += [f"récapitulatif : « {O.norm(x)} » absent" for x in lignes if O.norm(x) not in t]
    tout = " ".join(tx)
    pour_cent = {O.norm(f"{C.nb(x)} %") for p in etat["poutres"] for x in (p["majoration"], (p.get("origine") or {}).get("majoration")) if x is not None}
    out += [f"« {x} » : un pourcentage qui n'est pas la majoration" for x in re.findall(r"[\d,]+ %", tout) if x not in pour_cent]
    out += [f"« {x} » : un verdict" for x in ("vérifié", "Vérifié", "VÉRIFIÉ", "Conforme", "CONFORME", "η") if x in tout]
    return out


# ---------------------------------------------------------------- 1. chaque note : la parité, la page, les dessins
PDFS = {k: NT.pdf(copy.deepcopy(e), INFOS) for k, e in ETATS.items()}
PAGES = {k: pymupdf.open(stream=o) for k, o in PDFS.items()}
for k, etat in ETATS.items():
    faux = ecarts(etat, CALCULS[k], PDFS[k])
    chk(f"{k} ({PAGES[k].page_count} pages) : la garde, les tableaux, les formules et le panneau sont ceux du moteur ; ni verdict ni pourcentage", not faux, faux[:4])
    dehors = [(i + 1, w[4]) for i, p in enumerate(PAGES[k]) for w in p.get_text("words") if w[0] < 14 or w[1] < 14 or w[2] > p.rect.width - 14 or w[3] > p.rect.height - 14]
    chk(f"{k} : aucun mot dans la marge de la page", not dehors, dehors[:4])


def dessins(p: dict, r: dict) -> list:
    """Les (plus petit texte, hauteur) des dessins de la planche, tels que posés (pt)."""
    h = NT.H_COUPE if len(r["coupes"]) == 1 else NT.H_COUPES
    e, c, autres = DT.pour_note(r, NT.LARGE, NT.COLONNE, NT.S.coupe_w, h, NT.TEXTE_MINI)
    return [FI.texte_mini(e, NT.LARGE, None), FI.texte_mini(c, NT.S.coupe_w, h)] + [FI.texte_mini(a, NT.COLONNE, h) for a in autres]


tailles = {k: [round(t, 2) for p, r in zip(ETATS[k]["poutres"][:3], CALCULS[k]) for t in dessins(p, r)] for k in ETATS}
chk("aucun texte de dessin sous 6 pt une fois imprimé", all(t >= 6.0 for ts in tailles.values() for t in ts), tailles)
chk("la poutre très chargée : ses quatre coupes sont imprimées, celles qui ne tiennent pas dans le panneau sous « Autres coupes »",
    len(tailles["très chargée"]) > 2 and all(f"{x}–{x}" in PAGES["très chargée"][2].get_text() + PAGES["très chargée"][1].get_text() for x in "ABCD")
    and "Autres coupes" in PAGES["très chargée"][2].get_text(), tailles["très chargée"])
chk("une poutre courante tient sur UNE planche, trois poutres : la garde, le récapitulatif, puis les planches",
    PAGES["la poutre neuve"].page_count == 2 and "Récapitulatif — 3 poutres" in PAGES["trois poutres"][1].get_text(), PAGES["la poutre neuve"].page_count)

# (01/01/2027, relecture des dernières pages : une page entière pour une formule — le propriétaire, « le petit bout sur une deuxième page »)
talons = T.nouvel_etat()
T.modifier(talons, ["forme"], "deux_talons")
seule = lambda: pymupdf.open(stream=NT.pdf(copy.deepcopy(talons), INFOS)).page_count      # noqa: E731
mots = lambda o: [p.get_text("words") for p in pymupdf.open(stream=o)]      # noqa: E731
chk("la poutre neuve passée à deux talons : ses titres se resserrent, sa dernière formule ne prend pas une page de plus ; la note suivante "
    "reprend son air", seule() == 2 and len(NT.S._airs) == 1 and mots(NT.pdf(copy.deepcopy(ETATS["la poutre neuve"]), INFOS)) == mots(PDFS["la poutre neuve"]),
    (seule(), len(NT.S._airs)))
NT.S.aerations = NT.S.aerations[:1]                      # (l'erreur volontaire : un air qui ne se resserre plus)
chk("erreur volontaire : sans ce resserrement, la dernière formule est seule sur sa page", seule() == 3)
del NT.S.aerations

# ---------------------------------------------------------------- 2. le routeur, les refus
q = {"module": "taux", "action": "telecharger", "etat": TROIS, "quoi": "note_pdf", "infos": INFOS}
rep = json.loads(R.traiter(json.dumps(q)))
chk("le routeur rend la note entière, sous le nom de la note du site, au texte de celle faite ici", rep.get("ok") and rep["fichier"]["type"] == "application/pdf"
    and rep["fichier"]["nom"] == C.nom_fichier(f"Note de calcul - {INFOS['nom']}", "pdf")
    and O.pages(base64.b64decode(rep["fichier"]["base64"])) == O.pages(PDFS["trois poutres"]), rep.get("erreur") or rep.get("fichier", {}).get("nom"))
g = O.norm(O.pages(PDFS["trois poutres"], brut=True)[0])
chk("la garde porte le chantier, la note, la date et l'indice", all(O.norm(x) in g for x in (INFOS["chantier"], INFOS["nom"], "03/04/2026", "INDICE C", NT.TITRE_NOTE))
    or all(re.sub(r"\s", "", x) in re.sub(r"\s", "", g) for x in (INFOS["chantier"], INFOS["nom"], "03/04/2026", "INDICEC", NT.TITRE_NOTE)), g[:300])
try:
    refus = NT.pdf({"version": 2, "poutres": [], "actif": 0}, INFOS)[:5]
except ValueError as e:
    refus = str(e)
chk("une note sans poutre est refusée en clair ; un autre fichier demandé : None", "aucune poutre" in str(refus) and T.telecharger(TROIS, "autre", INFOS) is None, refus)

# ---------------------------------------------------------------- 3. les erreurs volontaires
for nom, fonction, ancien, nouveau in (
        ("une poutre oubliée", "sections", "for i, (p, r) in enumerate(zip(poutres, rs))]", "for i, (p, r) in enumerate(zip(poutres, rs[:-1]))]"),
        ("la masse d'un repère prise sur sa longueur", "_bordereau", 'C.fr(x["masse"], 2)', 'C.fr(x["l_totale"], 2)'),
        ("le taux sans la majoration", "_planche", "r['totaux']['taux_majore']", "r['totaux']['taux']"),
        ("l'avertissement grave tu", "_bordereau", 'if a["grave"]]\n', 'if False]\n'),
        ("le total du récapitulatif sans la majoration", "_recapitulatif", 'sn["masse_majoree"]', 'sn["masse"]'),
        ("les retours d'un étrier tus", "_longueurs", '+ ["l_etrier"]', "")):
    with MU.muter(NT, fonction, ancien, nouveau):
        faux = ecarts(TROIS, CALCULS["trois poutres"], NT.pdf(copy.deepcopy(TROIS), INFOS))
    chk(f"mutation « {nom} » : la parité rougit", faux != [])

# ---------------------------------------------------------------- 4. comme dans le navigateur
nav = [ETATS["deux talons"], TROIS]
s = O.sonde("taux", nav, INFOS, liste="poutres")
chk("navigateur : la note se fait sans fontTools ni accélérateurs C, avec les seules polices du paquet, au texte de CPython",
    "erreur" not in s and not s["fonttools"] and not s["rl_accel"] and [O.pages(o) for o in s["sorties"]] == [O.pages(NT.pdf(copy.deepcopy(x), INFOS)) for x in nav]
    and set(s["polices"]) <= set(K.NOTE_POLICES), s.get("erreur"))
hors = [f for f in s.get("note", ["?"]) if not f.startswith(("ndc_pdf/", "site/note_pdf/")) and f.split("/")[0] not in K.PAQUETS_ENTIERS]
chk("navigateur : elle ne charge ni numpy, ni un fichier hors des deux paquets", not s.get("numpy", True) and not hors, hors)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
