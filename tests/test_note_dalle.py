# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Dalles béton armé » sur le site (api_web/note_dalle.py — S4, décision de l'ingénieur du
09/11/2026), les deux types (Dalle CSP, Prédalle + dalle CSP), vérifiée en Python ordinaire.

- UN SEUL CALCUL : pour chaque cas (CSP et prédalle, une et plusieurs dalles et sections, treillis par nappe, treillis +
  renforts, gros Ø, moments sur les deux faces, axe saisi, centre de gravité imposé, verrouillée…), la planche donnée au
  kit (``N.planche``) porte les grandeurs du moteur du site, elles-mêmes — axes, y_G, d, A_s,req, A_s,min, A_s, états,
  h_u,min, h_min, τ, τ_adm (jusqu'au 29/12/2026, un second calcul, celui de l'ancien écran, remplissait la planche ;
  cette suite comparait les deux, et chaque note aussi avant de sortir) ;
- le TEXTE de chaque planche écrit ces chiffres (aux arrondis de la note : mm² entiers, cm et kN·m au dixième, N/mm² au
  centième), et l'écran les mêmes (A_s,néc, A_s, état du bloc) ;
- les nappes posées l'une sur l'autre passent (l'axe effectif du site, renfort secondaire S3 compris, et la nappe
  secondaire posée sur un renfort principal plus haut que sa base, S5 : le calcul, la planche, la coupe de l'écran et le
  PDF lu par pdftotext disent le même axe, le même d, le même A_s,req — une mutation le garde) ; la coupe dessine
  chaque couche à l'axe du calcul ; le verdict d'une nappe non conforme sous 100 % (acier excessif, d ≤ 0) dit pourquoi ;
  l'état « Données incomplètes » ; les observations de l'écran (avertissements, périmètre de la prédalle et de la dalle CSP) ;
- le lecteur des fichiers de l'ancienne application (beton/dalle/fichier.py) est retiré (28/12/2026) ;
- le PDF sort (garde + une planche par section, tous types), pdftotext y lit les noms et les chiffres ; le routeur le
  rend en base 64 ;
- la note se fait dans les conditions du navigateur (fontTools, accélérateurs C, streamlit, numpy, matplotlib refusés ;
  Pillow factice ; les seules polices du paquet) — et le contrôle dit ce qu'elle charge de plus que celle de la poutre ;
- MUTATIONS : une hauteur utile décalée, une grandeur mal nommée, une section oubliée, l'empilement retiré, l'état, les
  niveaux de la coupe, le verdict, les observations retirés — chacune fait rougir le contrôle qui la garde.

    /usr/bin/python3.12 tests/test_note_dalle.py
"""
import base64
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import dalle as P  # noqa: E402
from api_web import dalle_positions as POS  # noqa: E402
from api_web import note_dalle as N  # noqa: E402
from api_web import routeur as R  # noqa: E402
from beton.dalle import entree as EN  # noqa: E402
from beton.dalle import moteur as MO  # noqa: E402
from ndc_pdf import data as ND  # noqa: E402
import compositions_dessin as CD  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def proche(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def cas(*saisies, base=None):
    """Une note saisie comme à l'écran (api_web/dalle.modifier) ; chaque saisie doit passer."""
    e = copy.deepcopy(base) if base else P.nouvel_etat()
    for chemin, valeur in saisies:
        msg = P.modifier(e, chemin, valeur)
        assert msg is None, (chemin, valeur, msg)
    return e


S0 = ["sections", 0]


def F(f):
    return S0 + ["faces", f, "couches"]


CAS = {
    "CSP neuve (sans effort)": cas(),
    "CSP · M_y,inf = 28 (treillis par défaut)": cas((S0 + ["My_inf"], 28)),
    "CSP · moments sur les deux faces et les deux directions, V": cas(
        (S0 + ["Mx_inf"], 22), (S0 + ["Mx_sup"], 14), (S0 + ["My_inf"], 35), (S0 + ["My_sup"], 18), (S0 + ["V"], 60)),
    "CSP · principale X": cas((["dir_principale"], "X"), (S0 + ["Mx_inf"], 30), (S0 + ["My_inf"], 12), (S0 + ["V"], 25)),
    "CSP · treillis par nappe 8/10/100/150 en bas, 6/6/150/150 en haut": cas(
        (S0 + ["nappes", "inf", "treillis"], "8/10/100/150"), (S0 + ["nappes", "sup", "treillis"], "6/6/150/150"),
        (S0 + ["My_inf"], 24), (S0 + ["Mx_inf"], 15), (S0 + ["My_sup"], 8)),
    "CSP · treillis + renforts, renfort secondaire empilé (S3)": cas(
        (S0 + ["nappes", "inf", "mode"], "treillis_renforts"), (F("inf_x") + ["+"], 1), (S0 + ["My_inf"], 40), (S0 + ["Mx_inf"], 25)),
    "CSP · gros Ø (Ø25/150 en bas, Ø20/200 en haut), h = 30": cas(
        (["h"], 30), (S0 + ["nappes", "inf", "mode"], "barres"), (F("inf_y") + [0, "d"], 25), (F("inf_x") + [0, "d"], 25),
        (S0 + ["nappes", "sup", "mode"], "barres"), (F("sup_y") + [0, "d"], 20), (F("sup_y") + [0, "esp"], 200), (F("sup_x") + [0, "d"], 20),
        (S0 + ["My_inf"], 120), (S0 + ["My_sup"], 60), (S0 + ["Mx_inf"], 70)),
    "CSP · trois renforts sur une face (n barres, barres, treillis)": cas(
        (F("inf_y") + ["+"], 1), (F("inf_y") + ["+"], 1), (F("inf_y") + [2, "type"], "barres"), (F("inf_y") + [2, "d"], 16),
        (F("inf_y") + ["+"], 1), (F("inf_y") + [3, "type"], "treillis"), (F("inf_y") + [3, "treillis"], "8/8/150/150"),
        (S0 + ["My_inf"], 75), (S0 + ["Mx_inf"], 20)),
    "CSP · axe saisi et centre de gravité imposé": cas(
        (F("inf_y") + ["+"], 1), (F("inf_y") + [1, "dist"], "6,5"), (S0 + ["faces", "sup_x", "yG"], "4,2"), (S0 + ["My_inf"], 30),
        (S0 + ["Mx_sup"], 10)),
    "CSP · enrobage nul (lu 3 cm) et jeu premier lit 0,5": cas((["enrobage"], 0), (["jeu_premier_lit"], "0,5"), (S0 + ["My_inf"], 26)),
    "CSP · B400, γs 1,15, C20/25, bande de 50 cm": cas(
        (["fyk"], "400"), (["gamma_s"], "1,15"), (["beton"], "C20/25"), (["b"], 50), (S0 + ["My_inf"], 14), (S0 + ["V"], 20)),
    "CSP · acier excessif (Ø40/100 en bas)": cas(
        (S0 + ["nappes", "inf", "mode"], "barres"), (F("inf_y") + [0, "d"], 40), (F("inf_y") + [0, "esp"], 100), (S0 + ["My_inf"], 20)),
    "CSP · d utile ≤ 0 (axe saisi au-delà de h)": cas((F("inf_y") + [0, "dist"], "21"), (S0 + ["Mx_sup"], 10)),
    "CSP · d utile ≤ 0 au-delà de 100 % (moment sur la face)": cas((F("inf_y") + [0, "dist"], "21"), (S0 + ["My_inf"], 10)),
    "CSP · hauteur insuffisante et τ > τ_adm,I": cas((S0 + ["My_inf"], 160), (S0 + ["V"], 400)),
    "CSP · nappes X et Y au même niveau (axe saisi)": cas((F("inf_x") + [0, "dist"], "3,5"), (S0 + ["My_inf"], 20), (S0 + ["Mx_inf"], 15)),
    "CSP · trois sections": cas(
        (S0 + ["My_inf"], 20), (["sections", "+"], 1), (["sections", 1, "My_sup"], 32), (["sections", 1, "V"], 45),
        (["sections", "+"], 1), (["sections", 2, "Mx_inf"], 18)),
    "CSP · verrouillée": cas((S0 + ["My_inf"], 28), (S0 + ["Mx_sup"], 9), (["verrou"], True)),
    "Prédalle · neuve sollicitée": cas((["type"], "predalle"), (S0 + ["My_inf"], 28), (S0 + ["Mx_inf"], 12), (S0 + ["V"], 40)),
    "Prédalle · renforts en bas et en haut, principale X": cas(
        (["type"], "predalle"), (["dir_principale"], "X"), (F("inf_x") + ["+"], 1), (F("sup_y") + ["+"], 1), (S0 + ["Mx_inf"], 30),
        (S0 + ["My_sup"], 14), (S0 + ["V"], 30)),
    "Prédalle · peau de 4 cm, base Ø16 qui en sort": cas(
        (["type"], "predalle"), (["h_pre"], 4), (S0 + ["nappes", "inf", "mode"], "barres"), (F("inf_y") + [0, "d"], 16), (S0 + ["My_inf"], 25)),
    # (DAL5b : un treillis unique a ses fils X soudés DANS la peau ; la règle de position du 13/11/2026 : en barres aussi, la base
    #  X est dans la peau, posée sur la base Y — seuls deux RENFORTS, X et Y, se croisent encore sur la prédalle)
    "Prédalle · couches croisées sur la prédalle (renforts X et Y)": cas(
        (["type"], "predalle"), (S0 + ["nappes", "inf", "mode"], "barres"), (F("inf_y") + [0, "d"], 10), (F("inf_y") + [0, "esp"], 100),
        (F("inf_x") + [0, "d"], 10), (F("inf_x") + [0, "esp"], 100), (F("inf_y") + ["+"], 1), (F("inf_x") + ["+"], 1), (S0 + ["My_inf"], 30),
        (S0 + ["Mx_inf"], 10)),
    "Prédalle · gros Ø en haut (renfort 4 Ø20 secondaire empilé)": cas(
        (["type"], "predalle"), (["h"], 25), (F("sup_x") + ["+"], 1), (F("sup_x") + [1, "n"], 4), (F("sup_x") + [1, "d"], 20),
        (S0 + ["Mx_sup"], 40), (S0 + ["My_sup"], 30), (S0 + ["My_inf"], 22)),
}
e2 = cas((S0 + ["My_inf"], 28), (S0 + ["V"], 30))
P.gerer_elements(e2, "ajouter")
CAS["deux dalles : CSP puis prédalle"] = cas((["type"], "predalle"), (S0 + ["Mx_inf"], 20), (["sections", "+"], 1),
                                             (["sections", 1, "My_sup"], 16), base=e2)
e3 = copy.deepcopy(CAS["deux dalles : CSP puis prédalle"])
e3["dalles"][1]["gamma_s"] = 1.15                                     # une note relue (un .stab) : γs propre à la dalle
CAS["deux dalles, γs différents (note relue)"] = P.normaliser(e3)
CAS["deux dalles, γs différents (note relue)"].pop(P.CLE_AVIS, None)

N_SECTIONS = sum(len(d["sections"]) for e in CAS.values() for d in e["dalles"])


# ---------------------------------------------------------------- 1. UN SEUL CALCUL : la planche porte les grandeurs du moteur du site
# (29/12/2026, migration, étape 5 — la suite SUIT : elle comparait, à 1e-9 près, le second calcul de la planche
#  — modules/export_pdf_dalle._compute_section, sur les valeurs traduites par N.valeurs — au moteur du site. Le second calcul
#  et la traduction sont retirés : la planche LIT le moteur. La liste des paires, écrite ici à la main, reste : elle tient la
#  table des noms de N.planche, à l'égalité exacte.)
N_PAIRES = [0]


def ecarts_parite(etat):
    """Les écarts (planche donnée au kit ↔ moteur du site) d'une note : chaque grandeur de la planche est celle du moteur,
    à l'égalité exacte (même valeur, même type). La liste des paires est celle du test, pas la table de ``N.planche``."""
    out = []
    for d in etat["dalles"]:
        r = P._calculer(d)
        for s, rs in zip(d["sections"], r["sections"], strict=True):
            Rp = N.planche(s, rs)
            g = rs["grandeurs"]
            paires = [("hu_min", Rp["hmin"], g["hu_min"]), ("h_min", Rp["h_min_dalle"], g["h_min"]),
                      ("M_hauteur", Rp["M_max"], g["M_hauteur"]), ("yG_hauteur", Rp["e_cdg_gov"], g["yG_hauteur"]),
                      ("As_max", Rp["As_max"], g["As_max"]), ("fyd", Rp["fyd"], g["fyd"]),
                      ("enrobage", Rp["enrob_beton"], g["enrobage_calcul"]), ("h_pre", Rp["h_pre"], g.get("h_pre", 0.0))]
            for f in EN.FACES:
                cote, dk = f.split("_")
                D = Rp["dirs"][dk]
                geo = D[f"geo_{cote}"]
                paires += [(f"yG_{f}", geo["e_cdg"], g[f"yG_{f}"]), (f"d_{f}", D["di" if cote == "inf" else "ds"], g[f"d_{f}"]),
                           (f"M_{f}", D[f"M_{cote}"], g[f"M_{cote}_{dk}"]),
                           (f"As_req_{f}", D[f"As_req_{cote}"], g[f"As_req_{f}"]), (f"As_min_{f}", D[f"As_min_{cote}"], g[f"As_min_{f}"]),
                           (f"As_{f}", D[f"As_{cote}"], g[f"As_{f}"]), (f"As_pm_{f}", geo["As_pm"], rs["faces"][f]["As_pm"]),
                           (f"besoin_{f}", max(D[f"As_req_{cote}"], D[f"As_min_{cote}"]), g[f"besoin_{f}"]),
                           (f"etat_{f}", D[f"etat_{cote}"], g[f"etat_{f}"])]
                paires += [(f"axe {f} {j}", c["e"], c_s["e"]) for j, (c, c_s) in enumerate(zip(geo["couches"], rs["faces"][f]["couches"]))]
                if len(geo["couches"]) != len(rs["faces"][f]["couches"]):
                    out.append((d["nom"], rs["nom"], f, "couches"))
            Sh = Rp["shear"]
            if g["V"] > 0:
                paires += [("tau", Sh["tau"], g["tau"]), ("tau_adm", Sh["tau_adm"], g["tau_adm"]), ("etat_tau", Sh["etat_tau"], g["etat_tau"])]
            elif Sh is not None:
                out.append((d["nom"], rs["nom"], "τ sans V"))
            N_PAIRES[0] += len(paires)
            out += [(d["nom"], rs["nom"], k, a, b) for k, a, b in paires if not (a == b and type(a) is type(b))]
            # (le harnais SUIT, audit du 23/12/2026, BETO-01 : la planche est celle de la PLEINE prédalle, dont le moteur garde
            #  l'état. ÉCART ASSUMÉ : l'état du site est le pire de celui-là et de ceux du joint)
            if (Rp["etat_global"] != sans_joint(rs) or Rp["etat_h"] != g["etat_hauteur"]
                    or rs["statut"] != MO.fusion_statuts(sans_joint(rs), *(v["etat"] for v in rs["verifications"] if v.get("joint")))):
                out.append((d["nom"], rs["nom"], "statut", Rp["etat_global"], rs["statut"]))
    return out


def sans_joint(rs):
    """L'état d'une section sans le joint des prédalles : celui de la dalle pleine, ou de la pleine prédalle."""
    return rs.get("pleine_predalle", rs)["statut"]


ecarts = []
for nom, e in CAS.items():
    ecarts += [(nom,) + x for x in ecarts_parite(e)]
chk(f"un seul calcul : {len(CAS)} cas, {N_SECTIONS} sections, {N_PAIRES[0]} grandeurs lues — la planche porte les axes, y_G, d, "
    "A_s,req, A_s,min, A_s, états, h_min, τ du moteur du site, à l'égalité exacte",
    not ecarts and len(CAS) >= 15 and N_SECTIONS >= 25 and N_PAIRES[0] >= 25 * 44, ecarts[:4])
chk("le second calcul n'existe plus : ni modules/export_pdf_dalle.py, ni la traduction N.valeurs, ni la comparaison N.ecarts",
    not os.path.exists(os.path.join(RACINE, "modules", "export_pdf_dalle.py")) and not hasattr(N, "valeurs") and not hasattr(N, "ecarts"))
n_couches = sum(len(s["faces"][f]["couches"]) for e in CAS.values() for d in e["dalles"] for s in d["sections"] for f in EN.FACES)
n_empilees = sum(POS.empilee(d, s, f, j) for e in CAS.values() for d in e["dalles"] for s in d["sections"] for f in EN.FACES
                 for j in range(len(s["faces"][f]["couches"])))
chk(f"… dont {n_empilees} couches posées par le site sur la nappe principale (sur {n_couches}) : l'empilement est couvert",
    n_empilees >= 40, n_empilees)
refus = []
for nom, e in CAS.items():
    try:
        N.resultats(e)
    except ValueError as err:
        refus.append((nom, str(err)))
chk("chaque cas donne ses planches : aucune note refusée", not refus, refus[:2])


# ---------------------------------------------------------------- 2. le TEXTE de la planche écrit les chiffres de l'écran
def lire_planches(etat):
    """(sections mises en forme, planches) d'une note."""
    return N.sections(etat), N.resultats(etat)


def textes_planche(sec):
    """Tout le texte d'une planche : formules, lignes, verdicts, données."""
    out = []
    for v in sec["verifs"]:
        out.append(v["titre"])
        for it in v["items"]:
            out += [str(x) for x in it[1:]]
        out += [k["texte"] for k in v["verdicts"]]
    for _, rows in sec["blocs"]:
        out += [" ".join(str(x) for x in row if x) for row in rows]
    return "\n".join(out)


manques, n_chiffres, n_joints = [], 0, 0
for nom, e in CAS.items():
    secs, pls = lire_planches(e)
    for sec, pl in zip(secs, pls):
        rs, g = pl["site"], pl["site"]["grandeurs"]
        par_cle = {v["cle"]: v for v in rs["verifications"]}
        p = rs["principale"]
        verifs_ = sec["verifs"]
        # 1 hauteur : h_u,min et h_min au dixième
        v1 = verifs_[0]
        attendus = [(v1, rf"\res{{{ND.fn(g['hu_min'], 1)} \u{{cm}}}}"), (v1, rf"\res{{{ND.fn(g['h_min'], 1)} \u{{cm}}}}")]
        # 2 à 5 : chaque nappe, dans l'ordre de l'écran
        for v_pdf, f in zip(verifs_[1:5], MO.ordre_faces(p)):
            cote, dk = f.split("_")
            if not v_pdf["items"][0][1].endswith(f" {dk.upper()}") or ("inférieur" in v_pdf["items"][0][1]) != (cote == "inf"):
                manques.append((nom, rs["nom"], f, "ordre", v_pdf["items"][0][1]))
            attendus += [(v_pdf, rf"\res{{{ND.fn(g[f'd_{f}'], 1)} \u{{cm}}}}"), (v_pdf, rf"\res{{{ND.fn(g[f'As_req_{f}'], 0)} \u{{mm}}^{{2}}}}"),
                         (v_pdf, rf"\res{{{ND.fn(g[f'As_min_{f}'], 0)} \u{{mm}}^{{2}}}}"), (v_pdf, f"({ND.fn(g[f'As_pm_{f}'], 0)} mm²/m)")]
            verdict = v_pdf["verdicts"][0]["texte"].replace(C.NBSP, " ")
            if par_cle[f]["etat"] == MO.OK:
                attendus_v = [f"{ND.fn(g[f'As_{f}'], 0)} mm² ≥", f"{ND.fn(g[f'besoin_{f}'], 0)} mm²"]
            elif par_cle[f]["taux"] > 1 and "d_utile_negatif" not in par_cle[f]["motifs"]:
                attendus_v = [f"{ND.fn(g[f'As_{f}'], 0)} mm² <", f"{ND.fn(g[f'besoin_{f}'], 0)} mm²"]
            else:
                attendus_v = []                      # acier excessif, d ≤ 0 (quel que soit le taux) : contrôlés plus bas
            manques += [(nom, rs["nom"], f, t, verdict) for t in attendus_v if t not in verdict]
            if (v_pdf["verdicts"][0]["etat"] == "ok") != (par_cle[f]["etat"] == MO.OK):
                manques.append((nom, rs["nom"], f, "couleur du verdict"))
            n_chiffres += 4 + len(attendus_v)
        if rs.get("joint"):
            # le JOINT (lot 5) : dans le bloc de l'armature inférieure SECONDAIRE (3e) — la ligne des barres de couture
            # (2 × le côté, d au joint), A_s,req au joint, A_s,min et la hauteur au joint quand ils gouvernent ; son verdict,
            # le second (COURT, 14/11/2026 : l₀ et la pose détaillée sont dans la fenêtre de calcul de l'écran)
            vj = sec["verifs"][2]
            jt = rs["joint"]
            attendus += [(vj, f"2 × {ND.fn(jt['longueur']['cote'], 0)} cm : d = {ND.fn(g['h'], 0)} − {ND.fn(jt['yG'], 1)} = "
                              f"{ND.fn(g['d_joint'], 1)} cm"), (vj, rf"\res{{{ND.fn(g['As_req_joint'], 0)} \u{{mm}}^{{2}}}}")]
            if g["As_min_joint"] > g["As_req_joint"]:
                attendus.append((vj, rf"\res{{{ND.fn(g['As_min_joint'], 0)} \u{{mm}}^{{2}}}}"))
            if par_cle["hauteur"].get("face") == "joint":
                attendus.append((vj, rf"\res{{{ND.fn(g['h_min_joint'], 1)} \u{{cm}}}}"))
            vjs = next(v_ for v_ in rs["verifications"] if v_["cle"] == "joint")
            if len(vj["verdicts"]) < 2 or (vj["verdicts"][1]["etat"] == "ok") != (vjs["etat"] == MO.OK) or not vj["verdicts"][1]["texte"].startswith("Au joint"):
                manques.append((nom, rs["nom"], "joint", "verdict", vj["verdicts"]))
            n_joints += 1
        if g["V"] > 0:
            v6 = verifs_[5]
            attendus += [(v6, rf"\res{{{ND.fn(g['tau'], 2)} \u{{N/mm}}^{{2}}}}")]
            if ND.fn(g["tau_adm"], 2) not in v6["items"][1][3]:
                manques.append((nom, rs["nom"], "tau_adm"))
        for v_pdf, t in attendus:
            n_chiffres += 1
            if t not in "\n".join(str(it[2]) for it in v_pdf["items"] if len(it) > 2) + "\n".join(str(it[1]) for it in v_pdf["items"]):
                manques.append((nom, rs["nom"], v_pdf["titre"], t))
        soll = dict((row[1], row[2]) for row in sec["blocs"][2][1])
        for k, sym in (("Mx_inf", "M_{x,inf}"), ("Mx_sup", "M_{x,sup}"), ("My_inf", "M_{y,inf}"), ("My_sup", "M_{y,sup}"), ("V", "V_{max}")):
            n_chiffres += 1
            if soll.get(sym) != ND.fn(rs[k], 1):
                manques.append((nom, rs["nom"], k, soll.get(sym), rs[k]))
chk(f"le texte de chaque planche écrit les chiffres du moteur du site ({n_chiffres} chiffres : h_u,min, h_min, d, A_s,req, "
    "A_s,min, A_s/m, A_s, A_s,néc, τ, τ_adm, efforts), dans l'ordre des nappes de l'écran — et, chaque prédalle, le bloc du JOINT "
    f"dans le bloc de l'armature inférieure secondaire ({n_joints} planches : 2 × le côté, d, A_s,req, son verdict ; "
    "A_s,min et la hauteur au joint quand ils gouvernent)", not manques and n_joints >= 3, manques[:4])

# l'écran affiche les mêmes chiffres (la ligne de chaque nappe : A_s,néc et A_s, et l'état du bloc), aux mêmes arrondis
ecran, ecarts_arrondi, n_ecran = [], [], 0
ETATS_ECRAN = {"Conforme": "Vérifié", "Non conforme": "Non vérifié", "Données incomplètes": N.ETAT_INCOMPLET}
BLOC = re.compile(r'<section class="et-bloc (\w+)" data-section="(\d+)">.*?<span class="e">([^<]+)</span>', re.S)
for nom, e in CAS.items():
    for i in range(len(e["dalles"])):
        ee = copy.deepcopy(e)
        ee["actif"] = i
        res = P.resultat(ee)
        html_ = res["resultat"].replace(C.FINE, " ")
        secs = N.sections(ee)
        debut = sum(len(d["sections"]) for d in e["dalles"][:i])
        etats_ecran = [x[2] for x in BLOC.findall(res["resultat"])]
        for k, s in enumerate(P._calculer(e["dalles"][i])["sections"]):
            sec = secs[debut + k]
            if ETATS_ECRAN.get(etats_ecran[k]) != sec["etat"]:
                ecran.append((nom, s["nom"], etats_ecran[k], sec["etat"]))
            for v in s["verifications"]:
                if v["cle"] not in EN.FACES or P._sous_limite_non_conforme(v) or "d_utile_negatif" in v["motifs"]:
                    continue                      # acier excessif, d ≤ 0 (quel que soit le taux) : contrôlés plus bas
                for x in (v["valeur"], v["limite"]):
                    n_ecran += 1
                    if f"{C.fr(x, 0).replace(C.FINE, ' ')}" not in html_:
                        ecran.append((nom, s["nom"], v["cle"], x))
                    # (lot DH, étape 5, S3 point 10 — le harnais SUIT : la note écrit aussi ses milliers à l'espace fine, le même
                    # texte que l'écran, à l'octet ; avant, « 1125 » dans la note)
                    if C.fr(x, 0) != ND.fn(x, 0):
                        ecarts_arrondi.append((nom, v["cle"], x))
chk(f"l'écran montre les mêmes A_s,néc et A_s ({n_ecran} chiffres) et le même état de chaque section que la planche",
    not ecran, ecran[:3])
chk("… écrits pareil : aucun chiffre n'est arrondi autrement dans la note (C.fr, demi vers l'extérieur ; fn, demi au pair : "
    "ils ne diffèrent que sur une valeur binaire exactement à mi-chemin)", not ecarts_arrondi, ecarts_arrondi[:3])


# ---------------------------------------------------------------- 3. ce que le site ajoute : treillis par nappe, empilement, coupe, verdict, état
def planche(nom, k=0):
    secs, pls = lire_planches(CAS[nom])
    return secs[k], pls[k]


sec, pl = planche("CSP · treillis par nappe 8/10/100/150 en bas, 6/6/150/150 en haut")
t = textes_planche(sec)
chk("treillis par nappe : la planche dit le treillis de chaque direction (8/10/100/150 en Y, sa transposée 10/8/150/100 en X)",
    "On prend Treillis 8/10/100/150 (503 mm²/m)" in t and "On prend Treillis 10/8/150/100 (524 mm²/m)" in t, t[:200])

nom_s3 = "CSP · treillis + renforts, renfort secondaire empilé (S3)"
d_s3 = CAS[nom_s3]["dalles"][0]
sec, pl = planche(nom_s3)
axes = [c["e"] for c in pl["R"]["dirs"]["x"]["geo_inf"]["couches"]]
axes_y = [c["e"] for c in pl["R"]["dirs"]["y"]["geo_inf"]["couches"]]
# (la règle de position du 13/11/2026 : les positions réelles, puis l'axe de calcul ⌈réel + 1⌉ au 0,5 cm)
chk("S3 et DAL5b : la planche compte les axes de calcul du site — les fils X du treillis soudés sur les fils Y (3,5 + 0,5 + 0,5 = 4,5 → "
    "5,5), le renfort X (S3) dans leur plan, sur les fils Y (4,0 + 0,6 = 4,6 → 6,0) ; le renfort Y du « Mixte » posé SUR le treillis, sur le "
    "renfort X (5,2 + 0,6 = 5,8 → 7,0) ; les fils Y 3,5 → 4,5",
    axes == POS.axes(d_s3, d_s3["sections"][0])["inf_x"] == [5.5, 6.0]
    and axes_y == POS.axes(d_s3, d_s3["sections"][0])["inf_y"] == [4.5, 7.0]
    and [round(x, 9) for x in POS.positions(d_s3, d_s3["sections"][0])["inf_x"]] == [4.5, 4.6]
    and [round(x, 9) for x in POS.positions(d_s3, d_s3["sections"][0])["inf_y"]] == [3.5, 5.8],
    (axes, axes_y, POS.positions(d_s3, d_s3["sections"][0])))
# S5 de bout en bout : un renfort principal 3 Ø25 sous la nappe secondaire — le calcul, la planche, la coupe et le PDF disent la même
# chose (la nappe X posée sur le renfort Y : dessus 3 + 2,5 = 5,5, position 6,0, axe ⌈7,0⌉ = 7,0, d = 13,0 cm, A_s,req = 20·10⁶ /
# (300 × 130) = 513 mm²), et pas la base seule (position 4,5, axe 5,5 : d = 14,5, 460 mm²). DAL5b : S5 vaut pour des BARRES
# (Ø10/100 : le Ø et la section du treillis 10/10/100/100) ; le treillis, lui, pose son renfort Y sur lui (plus bas, DAL5b de bout en bout)
nom_s5 = "CSP · barres Ø10/100 + renfort principal 3 Ø25 (S5)"
e_s5 = cas((S0 + ["nappes", "inf", "mode"], "barres"), (F("inf_y") + [0, "d"], 10), (F("inf_y") + [0, "esp"], 100),
           (F("inf_x") + [0, "d"], 10), (F("inf_x") + [0, "esp"], 100), (F("inf_y") + ["+"], 1), (F("inf_y") + [1, "d"], 25),
           (S0 + ["My_inf"], 30), (S0 + ["Mx_inf"], 20))


def s5_bout_en_bout():
    """Le calcul, la planche, la coupe de l'écran et le PDF (pdftotext) de la note S5 : (passe, ce qu'on a lu)."""
    r_ = P._calculer(e_s5["dalles"][0])
    g_ = r_["sections"][0]["grandeurs"]
    secs_, pls_ = lire_planches(e_s5)
    v_ = next(v for v in secs_[0]["verifs"][1:5] if v["items"][0][1].endswith(" X") and "inférieur" in v["items"][0][1])
    txt_ = "\n".join(str(it[2]) for it in v_["items"] if len(it) > 2) + "\n".join(str(it[1]) for it in v_["items"])
    tmp_ = tempfile.mkdtemp()
    with open(os.path.join(tmp_, "s5.pdf"), "wb") as fh:
        fh.write(N.pdf(e_s5, {"nom_projet": nom_s5}))
    pdf_ = subprocess.run(["pdftotext", "-layout", os.path.join(tmp_, "s5.pdf"), "-"], capture_output=True, text=True).stdout
    shutil.rmtree(tmp_, ignore_errors=True)
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : la coupe est composée pour chaque feuille (PC, tablette, téléphone — part E2b) ;
    #  sa légende se lit UNE fois dans UNE composition, celle du PC)
    leg_ = re.findall(r"X · Ø10/100 · axe à \d+ · sur [^<]+", CD.pc(CD.dessin(P.resultat(copy.deepcopy(e_s5))["vues"][0]["svg"])))
    e_ = r_["sections"][0]["faces"]["inf_x"]["couches"][0]["e"]
    passe = (e_ == 7.0 and g_["d_inf_x"] == 13.0 and round(g_["As_req_inf_x"]) == 513
             and [c["e"] for c in pls_[0]["R"]["dirs"]["x"]["geo_inf"]["couches"]] == [7.0] and not ecarts_parite(e_s5)
             and rf"\res{{{ND.fn(13.0, 1)} \u{{cm}}}}" in txt_ and r"\res{513 \u{mm}^{2}}" in txt_
             and rf"\res{{{ND.fn(14.5, 1)} \u{{cm}}}}" not in txt_ and r"\res{460 \u{mm}^{2}}" not in txt_
             and leg_ == ["X · Ø10/100 · axe à 60 · sur renfort Y"]          # la légende commune (DAL5) : une fois, la position
             and "13,0 cm" in pdf_ and "513 mm" in pdf_)
    return passe, (e_, g_["d_inf_x"], round(g_["As_req_inf_x"], 1), leg_, txt_[:200])


passe5, lu5 = s5_bout_en_bout()
chk("S5 de bout en bout (renfort principal 3 Ø25 en inf. Y, M_x,inf = 20) : le calcul pose la base inf. X sur le renfort (position 6,0, axe "
    "7,0, d = 13,0 cm, A_s,req = 513 mm²) ; la planche compte la couche à 7,0 et écrit d = 13,0 cm et 513 mm² (et non 14,5 cm, 460 mm² de "
    "la base seule) ; la légende commune des coupes dit la position, « X · Ø10/100 · axe à 60 · sur renfort Y » ; pdftotext lit 13,0 cm "
    "et 513 mm dans le PDF", passe5, lu5)
# DAL5b de bout en bout : le même renfort 3 Ø25 sur un TREILLIS (la note neuve en « Mixte ») — posé SUR le treillis, sur les fils
# X (dessus 5,0) : position 5,0 + 1,25 = 6,25, axe ⌈7,25⌉ = 7,5 ; les fils X soudés restent à 4,5 (axe 5,5 : d_x = 14,5) ; y_G =
# (785,4 × 4,5 + 1 472,6 × 7,5) / 2 258,0 = 6,46 — d_y = 13,54 cm, A_s,req = 30·10⁶ / (300 × 135,4) = 738 mm² : le calcul, la
# planche, la coupe et le PDF disent la même chose
e_t5 = cas((S0 + ["nappes", "inf", "mode"], "treillis_renforts"), (F("inf_y") + [1, "d"], 25), (S0 + ["My_inf"], 30), (S0 + ["Mx_inf"], 20))
r_t5 = P._calculer(e_t5["dalles"][0])
g_t5 = r_t5["sections"][0]["grandeurs"]
secs_t5, pls_t5 = lire_planches(e_t5)
v_t5 = next(v for v in secs_t5[0]["verifs"][1:5] if v["items"][0][1].endswith(" Y") and "inférieur" in v["items"][0][1])
txt_t5 = "\n".join(str(it[2]) for it in v_t5["items"] if len(it) > 2) + "\n".join(str(it[1]) for it in v_t5["items"])
tmp_t5 = tempfile.mkdtemp()
with open(os.path.join(tmp_t5, "t5.pdf"), "wb") as fh:
    fh.write(N.pdf(e_t5, {"nom_projet": "DAL5b"}))
pdf_t5 = subprocess.run(["pdftotext", "-layout", os.path.join(tmp_t5, "t5.pdf"), "-"], capture_output=True, text=True).stdout
shutil.rmtree(tmp_t5, ignore_errors=True)
sv_t5 = P.resultat(copy.deepcopy(e_t5))["vues"][0]["svg"]
d_y5 = ND.fn(g_t5["d_inf_y"], 1)
chk(f"DAL5b de bout en bout (3 Ø25 en inf. Y sur le treillis, M_y,inf = 30) : le calcul pose le renfort à 6,25 (sur les fils X), axe 7,5 — "
    f"d_y = {d_y5} cm, A_s,req = {round(g_t5['As_req_inf_y'])} mm² (calculés à la main : 13,5 cm, 738 mm²) ; d_x = 14,5 cm (les fils X ne "
    "montent pas) ; la planche compte les couches Y à 4,5 et 7,5 ; la formule écrit d_y ; la légende dit la position, « R1 Y · 3 Ø25 · axe "
    "à 62,5 · sur le treillis » ; pdftotext lit d_y",
    [c["e"] for c in r_t5["sections"][0]["faces"]["inf_y"]["couches"]] == [4.5, 7.5] and r_t5["sections"][0]["faces"]["inf_x"]["couches"][0]["e"] == 5.5
    and d_y5 == "13,5" and round(g_t5["As_req_inf_y"]) == 738
    and g_t5["d_inf_x"] == 14.5 and [c["e"] for c in pls_t5[0]["R"]["dirs"]["y"]["geo_inf"]["couches"]] == [4.5, 7.5] and not ecarts_parite(e_t5)
    and rf"\res{{{d_y5} \u{{cm}}}}" in txt_t5 and "R1 Y · 3 Ø25 · axe à 62,5 · sur le treillis" in sv_t5
    and "axes : Y à 35 · X à 45" in sv_t5 and f"{d_y5} cm" in pdf_t5,
    (g_t5["d_inf_y"], g_t5["As_req_inf_y"], re.findall(r"R1 Y[^<]+", sv_t5), txt_t5[:160]))


def niveaux_coupe(sec, R_, rs):
    """(niveau dessiné, position RÉELLE du site, axe de calcul du générateur) de chaque couche de chaque schéma (mm) — ``rs`` :
    la section du résultat du site (api_web/dalle._calculer)."""
    p = R_["principale"]
    out = []
    for sch, dk in zip(sec["coupe"]["schemas"], [p, MO.direction_secondaire(p)]):
        for cle, dd in (("points", dk), ("filants", MO.direction_secondaire(dk))):
            for face in ("inf", "sup"):
                for c_d, c, c_r in zip(sch[f"{cle}_{face}"], R_["dirs"][dd][f"geo_{face}"]["couches"], rs["faces"][f"{face}_{dd}"]["couches"]):
                    out.append((round(c_d["e"], 6), round(c_r["e_reel"] * 10.0, 6), round(c["e"] * 10.0, 6)))
    return out


def coupe_juste(nom):
    sec, pl = planche(nom)
    rs = P._calculer(CAS[nom]["dalles"][0])["sections"][0]
    n_ = niveaux_coupe(sec, pl["R"], rs)
    return bool(n_) and all(a == b for a, b, _ in n_)


faux = [n for n in CAS if not coupe_juste(n)]
_rs3 = P._calculer(CAS[nom_s3]["dalles"][0])["sections"][0]
chk("la coupe dessine chaque couche (base et renforts, coupée ou filante) à sa position RÉELLE, celle de l'écran — tous les cas ; jamais à "
    "l'axe de calcul (le jeu de pose et l'arrondi n'entrent que dans le calcul : le cas S3, aucune couche au même niveau)",
    not faux and all(a != c_ for a, _, c_ in niveaux_coupe(planche(nom_s3)[0], planche(nom_s3)[1]["R"], _rs3)), faux[:3])
brut = ND.construire_sections_dalle(N.resultats(CAS[nom_s3]))[0]
chk("… ce que le générateur seul ne fait pas : il dessine ses axes de calcul, et écartait le renfort de sa base (le cas S3 le montre)",
    any(a != b for a, b, _ in niveaux_coupe(brut, pl["R"], _rs3)), niveaux_coupe(brut, pl["R"], _rs3))

sec, pl = planche("CSP · acier excessif (Ø40/100 en bas)")
vd = sec["verifs"][1]["verdicts"][0]
vb = ND.construire_sections_dalle(N.resultats(CAS["CSP · acier excessif (Ø40/100 en bas)"]))[0]["verifs"][1]["verdicts"][0]
chk("acier excessif : le verdict dit A_s > A_s,max (le générateur seul écrirait « A_s < requise », faux)",
    vd["etat"] == "ko" and "12 566 mm² > section d'armature maximale : 8 000 mm² (acier excessif)" in vd["texte"].replace(C.NBSP, " ").replace(C.FINE, " ")
    and "<" in vb["texte"], (vd, vb["texte"]))
sec, pl = planche("CSP · d utile ≤ 0 (axe saisi au-delà de h)")
vd = sec["verifs"][1]["verdicts"][0]
# (les fils Y saisis à 21 cm sur h = 20 : leur axe de calcul ⌈21 + 1⌉ = 22,0 ; d = 20 − 22 = −2,0 cm — avant la règle du 13/11/2026 :
#  21 + 0, d = −1,0)
chk("d utile ≤ 0 : le verdict dit d = −2,0 cm ≤ 0 (position des couches incompatible), en rouge",
    vd["etat"] == "ko" and "d = −2,0 cm ≤ 0" in vd["texte"].replace(C.NBSP, " "), vd)
# (13/11/2026) au-delà de 100 % aussi : la raison est dans le verdict de la face — l'observation qui la répétait est
# retirée (l'écran la dit dans la ligne rouge, api_web/plaque_compact.comparaison)
sec, pl = planche("CSP · d utile ≤ 0 au-delà de 100 % (moment sur la face)")
vd = sec["verifs"][1]["verdicts"][0]
chk("d utile ≤ 0 AU-DELÀ de 100 % (un moment sur la face) : le verdict dit encore d = −2,0 cm ≤ 0, et aucune observation ne le répète",
    vd["etat"] == "ko" and "d = −2,0 cm ≤ 0" in vd["texte"].replace(C.NBSP, " ")
    and not any("d utile ≤ 0" in o for o in N.observations_de(sec)), (vd, N.observations_de(sec)))
# (lot DH, étape 5 — vu en relisant les notes ; la poutre l'a depuis l'audit F1) la formule prend d = 0,1 cm comme le moteur : elle se
# recalcule. Avant : « 10·10⁶ / (333,3 · 0,9 · -20) = 33333 mm² »
_as = next(it[2] for it in sec["verifs"][1]["items"] if it[0] == "f" and it[1] == "Acier requis")
_n = [float(x.replace("\u202f", "").replace(",", ".")) for x in re.findall(r"\d[\d\u202f]*(?:,\d+)?", _as)]
chk("d utile ≤ 0 : « A_s,req = 10·10⁶ / (333,3 · 0,9 · 1) = 33 333 mm² » — la formule écrite redonne son résultat",
    r"0,9 \cdot 1}" in _as and "−" not in _as and abs(_n[0] * 10 ** _n[2] / (_n[3] * _n[4] * _n[5]) - _n[6]) < 1e-3 * _n[6], (_as, _n))

sec, pl = planche("CSP neuve (sans effort)")
chk("une section sans aucun effort n'est jamais « Vérifié » : « Données incomplètes » (l'écran aussi)",
    sec["etat"] == N.ETAT_INCOMPLET and pl["R"]["etat_global"] == "ok", sec["etat"])
sec, pl = planche("CSP · hauteur insuffisante et τ > τ_adm,I")
chk("hauteur insuffisante et τ > τ_adm,I : « Non vérifié », verdicts rouges (hauteur, τ)",
    sec["etat"] == "Non vérifié" and sec["verifs"][0]["verdicts"][0]["etat"] == "ko" and sec["verifs"][5]["verdicts"][0]["etat"] == "ko",
    sec["etat"])
sec, pl = planche("Prédalle · neuve sollicitée")
dims = dict((row[0], row[2]) for row in sec["blocs"][0][1])
chk("prédalle : DIMENSIONS dit la peau et le coulé en place (6 + 14 cm), la coupe la teinte",
    dims.get("dont prédalle préf.") == "6" and dims.get("dont coulé en place") == "14" and sec["coupe"]["h_pre"] == 60.0, dims)

# ---------------------------------------------------------------- 4. les OBSERVATIONS de l'écran
OBS = {
    "Prédalle · neuve sollicitée": ["Non vérifiés : la phase provisoire"],
    "Prédalle · peau de 4 cm, base Ø16 qui en sort": ["sort de la peau de 4,0 cm", "Non vérifiés"],
    "Prédalle · couches croisées sur la prédalle (renforts X et Y)": ["à des niveaux trop proches pour se croiser", "Non vérifiés"],
    # (le harnais suit — audit du 28/11/2026, DE-07 : la phrase ne parle plus de l'écran Streamlit, que l'utilisateur du site
    #  ne connaît pas)
    "CSP · enrobage nul (lu 3 cm) et jeu premier lit 0,5": ["Enrobage nul : le calcul pose les couches avec un enrobage de 3 cm."],
    "CSP · nappes X et Y au même niveau (axe saisi)": ["les armatures X et Y inférieures sont posées au même niveau",
                                                       "Rendre la position saisie à l'automatique"],
    # (le harnais suit — audit du 28/11/2026, DE-01 : une géométrie saisie que l'écran calculait sans un mot est dite, à
    #  l'écran et dans la note — un y_G imposé hors de ses couches, des fils saisis au-delà de h dans l'enrobage du dessus)
    "CSP · axe saisi et centre de gravité imposé": ["y_G imposé à 4,2 cm, hors de ses couches", "est surestimé"],
    "CSP · d utile ≤ 0 (axe saisi au-delà de h)": ["entre dans l'enrobage de la face opposée"],
    "CSP · d utile ≤ 0 au-delà de 100 % (moment sur la face)": ["entre dans l'enrobage de la face opposée"],
}
faux = []
for nom, attendus in OBS.items():
    sec, pl = planche(nom)
    obs = " | ".join(N.observations_de(sec))
    faux += [(nom, a, obs[:120]) for a in attendus if a not in obs]
    if "<" in obs or "&" in obs:
        faux.append((nom, "balisage", obs[:120]))
# (petits chantiers, 10/11/2026) une dalle CSP dit AUSSI ce qui n'est pas vérifié (flèche, fissuration) — son périmètre,
# sur sa première planche — : une dalle CSP sans avertissement n'a QUE lui
_csp = N._texte(P.PERIMETRE_CSP)
sans = [n for n in CAS if n not in OBS and not n.startswith(("Prédalle", "deux dalles")) and N.observations_de(planche(n)[0]) != [_csp]]
chk("les observations de la planche sont celles que l'écran affiche sous la section (avertissements, périmètre de la "
    "prédalle ou de la dalle CSP), en texte ; une dalle CSP sans avertissement n'a que son périmètre (flèche, fissuration non vérifiées)",
    not faux and not sans, (faux[:2], sans[:3]))
# le périmètre : une source pour l'écran et la note (api_web/dalle.texte_perimetre)
r_p = P.resultat(copy.deepcopy(CAS["Prédalle · neuve sollicitée"]))
_d_csp = CAS["CSP · M_y,inf = 28 (treillis par défaut)"]
r_c = P.resultat(copy.deepcopy(_d_csp))
# (13/11/2026 : sous le résultat, la seule phrase « Non vérifié(e)s » — la fin du périmètre, ``non_verifies`` ; le
#  périmètre entier au pied de chaque fenêtre de calcul, et sur la première planche de la note)
_p0 = CAS["Prédalle · neuve sollicitée"]["dalles"][0]
chk("le périmètre de la prédalle, et celui de la dalle CSP (flèche, fissuration non vérifiées), sont le texte de l'écran "
    "(api_web/dalle.texte_perimetre, une source pour les deux) — entier dans les fenêtres de calcul et sur la première planche de "
    "la note, sa dernière phrase (« Non vérifié(e)s : … ») sous le résultat",
    P.texte_perimetre(_p0) in r_p["volets"] and P.non_verifies(_p0) in r_p["resultat"] and P.texte_perimetre(_p0).endswith(P.non_verifies(_p0))
    and N._texte(P.texte_perimetre(_p0)) in N.observations_de(planche("Prédalle · neuve sollicitée")[0])
    and P.texte_perimetre(_d_csp["dalles"][0]) == P.PERIMETRE_CSP and "la flèche et la fissuration" in P.PERIMETRE_CSP
    and P.PERIMETRE_CSP in r_c["volets"] and P.NON_VERIFIEES_CSP in r_c["resultat"]
    and _csp in N.observations_de(planche("CSP · M_y,inf = 28 (treillis par défaut)")[0]), "")


# ---------------------------------------------------------------- 5. le DOCUMENT : chaque planche en DEUX colonnes ; la suite
# d'une planche qui déborde : une page suivante, à la même mise en page — jamais une troisième colonne (le propriétaire,
# 14/11/2026 : « il ne faut pas que tu me crées une troisième colonne qui est moche » ; « le petit bout sur une deuxième
# page »). Chaque page dessinée est espionnée (``_page_planche`` du kit) : son nombre de colonnes, son titre de suite.
def construire(etat, pages=None, garde=None, suite=True):
    """Le document d'une note ; ``pages`` reçoit chaque page de planche du document RENDU (section, suite ?, colonnes),
    ``garde`` les lignes de son sommaire (section, nombre de pages annoncé) — les tracés à blanc de la garde et les
    constructions de mesure sont écartés. ``suite`` faux : la mutation, le kit sans ``planche_suite``."""
    fd, chemin = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    vues, gardes, vrai = [], [], N._style

    def espion():
        s_ = vrai()
        s_.planche_suite = suite
        vrai_page, vrai_garde = s_._page_planche, s_.garde_lignes

        def page_(d, doc, sec, ms, suite=False):
            C_, cols_ = vrai_page(d, doc, sec, ms, suite)
            vues.append((d, f"{sec['poutre']} — {sec['section']}", suite, len(cols_)))
            return C_, cols_

        def garde_(d, doc, lignes, *a, **k):
            gardes.append((d, [(lg["titre"], lg.get("pages", 1)) for lg in lignes]))
            return vrai_garde(d, doc, lignes, *a, **k)
        s_._page_planche, s_.garde_lignes = page_, garde_
        return s_
    N._style = espion
    try:
        d_ = N.document(etat, {}, chemin)
    finally:
        N._style = vrai
        os.remove(chemin)
    if pages is not None:
        pages.extend((nom_, suite_, n) for d0, nom_, suite_, n in vues if d0 is d_)
    if garde is not None:
        garde.extend(next(lg for d0, lg in gardes if d0 is d_))
    return d_


def avec_effort_tranchant(e):
    return any(s.get("V") for dd in e.get("dalles", []) for s in dd.get("sections", []))


def avec_joint_superieur(e):
    """Une prédalle dont un moment tend la face supérieure secondaire : elle se vérifie aussi au joint (audit du 23/12/2026, BETO-01)."""
    return any("joint_sup" in [v["cle"] for v in s["verifications"]] for dd in e.get("dalles", []) if dd.get("type") == "predalle"
               for s in P._calculer(dd)["sections"])


debordes, replis, reduites, colonnes, suites, attendues = [], [], [], [], [], []
for nom, e in CAS.items():
    pages_ = []
    d_ = construire(e, pages_)
    if d_.warnings:
        debordes.append((nom, d_.warnings))
    colonnes += [(nom, p) for p in pages_ if p[2] != 2]
    n_suites = sum(1 for p in pages_ if p[1])
    # (une PRÉDALLE dit aussi le JOINT — la direction secondaire vérifiée deux fois. Son bloc COURT la garde sur UNE page,
    #  comme la dalle ; seule la planche qui vérifie aussi l'effort tranchant — déjà pleine sans le joint : 9 pt libres —
    #  se poursuit, l'effort tranchant en page suivante. Le harnais SUIT, audit du 23/12/2026, BETO-01 : celle qui vérifie aussi
    #  la face SUPÉRIEURE au joint aussi — un bloc de six lignes de plus sur une planche pleine)
    predalle = any(dd.get("type") == "predalle" for dd in e.get("dalles", []))
    if n_suites:
        suites.append(nom)
        if not (predalle and (avec_effort_tranchant(e) or avec_joint_superieur(e))):
            attendues.append((nom, n_suites))
    if d_.replis:
        replis.append(nom)
    if d_.coupes_reduites:
        reduites.append(nom)
    if d_.n != 1 + len(pages_):
        debordes.append((nom, "pages", d_.n, len(pages_)))
chk("chaque planche de chaque cas tient sur ses pages (rien ne déborde, rien n'est perdu)", not debordes, debordes[:2])
chk(f"chaque page de chaque planche en DEUX colonnes de calcul — jamais trois ; sur UNE page, la dalle comme la prédalle et "
    f"son joint, sauf une prédalle qui vérifie aussi l'effort tranchant ou sa face supérieure au joint (sa suite en page suivante : {', '.join(suites)}) ; les "
    f"observations sous les données de la coupe ({len(reduites)} cas où la coupe leur cède de la place : {', '.join(reduites)}) ; "
    "aucune en fin de planche", not colonnes and not attendues and suites and not replis, (colonnes, attendues, replis))
# l'exemple du lot 5 (prédalle 20 cm, M_x = 30 kN·m/m, le joint à 102 %) : UNE page, les titres de la dalle — mesuré sur la
# planche que le propriétaire a vue en trois colonnes le 14/11/2026 ; et la MUTATION : le bloc du joint rallongé de deux
# lignes (le paragraphe d'avant) — la planche se poursuit, le contrôle rougit
EX_JOINT = cas((["type"], "predalle"), (S0 + ["Mx_inf"], 30), (S0 + ["My_inf"], 20))
EX_DALLE = cas((S0 + ["Mx_inf"], 30), (S0 + ["My_inf"], 20))
_pj, _pd = [], []
construire(EX_JOINT, _pj)
construire(EX_DALLE, _pd)
_titres_j = [v["titre"] for v in N.sections(EX_JOINT)[0]["verifs"]]
_titres_d = [v["titre"] for v in N.sections(EX_DALLE)[0]["verifs"]]
vrai_joindre = N.joindre


def joindre_long(v, rs, R):
    vrai_joindre(v, rs, R)
    v["items"].insert(-1, ("p", "Ø10/100 (785 mm²/m), sur la prédalle : e = 7,5 cm, d = 20 − 7,5 = 12,5 cm ; 2 × 55 cm "
                                "(l₀ = 536 mm), la pose et la longueur dites deux fois, comme avant le 14/11/2026"))


N.joindre = joindre_long
try:
    _pm = []
    construire(EX_JOINT, _pm)
finally:
    N.joindre = vrai_joindre
chk("l'exemple du lot 5 (prédalle, le joint à 102 %) : UNE page à deux colonnes, comme la dalle de mêmes efforts, et les "
    "MÊMES titres (« Armatures inférieures — direction secondaire »…) ; mutation — le bloc du joint rallongé de deux lignes : "
    "la planche se poursuit, le contrôle rougit",
    _pj == _pd == [("Dalle 1 — Section A", False, 2)] and _titres_j == _titres_d
    and "Armatures inférieures — direction secondaire" in _titres_j and len(_pm) == 2, (_pj, _pd, _titres_j, _pm))
# MESURER CE QUE L'ŒIL VOIT : sous ses observations, la coupe garde la place de ses étiquettes — aucun texte de la coupe
# n'en chevauche un autre (on espionne chaque texte écrit par la coupe, mesuré dans sa police et son corps ; les cotes
# verticales, écrites dans un repère tourné, sont à part). Balayage : épaisseurs de 12 à 60 cm, prédalle et CSP, de 0 à
# 4 observations, une coupe à un schéma (directions identiques) et à deux.
import ndc_pdf.section as SEC  # noqa: E402


def chevauchements_coupe(etat, n_obs):
    boites, vrai_txt, vrai_obs = [], SEC.draw_text, N.observations

    def espion(c, x, y, txt, font, size, color=None, align="left", **k):
        lw = vrai_txt(c, x, y, txt, font, size, color, align, **k)
        if boites and boites[-1][0][0] is not c:           # un nouveau document (le repli reconstruit la note)
            boites.clear()
        if abs(x) > 1.0:                                   # (0, y) : une cote verticale, dans un repère tourné
            g = x - (lw if align == "right" else (lw / 2 if align == "center" else 0))
            # (la PAGE aussi : une planche qui se poursuit redessine sa coupe sur sa page de suite, aux mêmes places)
            boites.append(((c, c.getPageNumber()), txt, g, g + lw, y - 0.22 * size, y + 0.78 * size))
        return lw
    SEC.draw_text = espion
    N.observations = lambda d, r, i: ([P.texte_perimetre(d) or "Observation d'essai, assez longue pour tenir sur deux lignes "
                                       "du panneau de gauche de la planche, sous la coupe de la section."] * n_obs)
    try:
        d_ = construire(etat)
    finally:
        SEC.draw_text, N.observations = vrai_txt, vrai_obs
    out = [(a[1], b[1]) for i, a in enumerate(boites) for b in boites[i + 1:]
           if a[0] == b[0] and a[2] < b[3] - 0.5 and b[2] < a[3] - 0.5 and a[4] < b[5] - 0.5 and b[4] < a[5] - 0.5]
    return out, d_


faux, n_essais, n_reduites, n_replis, n_suites = [], 0, 0, 0, 0
for type_ in ("coulee", "predalle"):
    for h in (12, 20, 30, 45, 60):
        base_ = cas((["type"], type_), (["h"], h), (S0 + ["My_inf"], 20), (S0 + ["Mx_sup"], 6), (S0 + ["V"], 30),
                    (F("sup_x") + ["+"], 1))
        for n_obs in range(5):
            n_essais += 1
            ch_, d_ = chevauchements_coupe(base_, n_obs)
            n_reduites, n_replis, n_suites = n_reduites + d_.coupes_reduites, n_replis + d_.replis, n_suites + (d_.n - 2)
            if ch_ or d_.warnings:
                faux.append((type_, h, n_obs, ch_[:2], d_.warnings))
une = cas((F("inf_x") + [0, "dist"], "3,5"), (F("sup_x") + [0, "dist"], "3,5"), (S0 + ["My_inf"], 20))   # X et Y au même niveau
chk("… une coupe à UN schéma (directions identiques, axes saisis)", len(N.sections(une)[0]["coupe"]["schemas"]) == 1)
for n_obs in range(5):
    n_essais += 1
    ch_, d_ = chevauchements_coupe(une, n_obs)
    n_reduites, n_replis, n_suites = n_reduites + d_.coupes_reduites, n_replis + d_.replis, n_suites + (d_.n - 2)
    if ch_ or d_.warnings:
        faux.append(("un schéma", 20, n_obs, ch_[:2], d_.warnings))
chk(f"sous ses observations, aucun texte de la coupe n'en chevauche un autre, et rien ne déborde ({n_essais} planches : "
    f"h de 12 à 60 cm, CSP et prédalle, 0 à 4 observations, un ou deux schémas ; {n_reduites} coupes réduites, "
    f"{n_replis} observations en fin de planche, {n_suites} pages de suite)",
    not faux and n_reduites > 0 and n_replis > 0, faux[:3])


def textes_coupe(secs):
    """Les textes écrits par la coupe (texte, x, y) pendant la construction des planches ``secs``."""
    vus, vrai_txt = [], SEC.draw_text

    def espion(c, x, y, txt, *a, **k):
        vus.append((txt, round(x, 3), round(y, 3)))
        return vrai_txt(c, x, y, txt, *a, **k)
    SEC.draw_text = espion
    try:
        fd, chemin = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        N._style().build(chemin, sections=secs, doc=ND.construire_doc({}, "x"))
        os.remove(chemin)
    finally:
        SEC.draw_text = vrai_txt
    return vus


secs_a = N.sections(CAS[nom_s3])
secs_b = N.sections(CAS[nom_s3])
for s_ in secs_b:
    s_["dessin"] = N._hauteur_coupe(s_)
chk("le dessinateur des planches à observations dessine la coupe même du kit (LARGEUR_ETIQUETTES = la place que "
    "styles.planche donne aux étiquettes) : mêmes textes aux mêmes places", textes_coupe(secs_a) == textes_coupe(secs_b)
    and len(textes_coupe(secs_a)) > 10, "")
# (lot DH, étape 5 — SUIT : une coupe tassée ne suffit plus à faire chevaucher ses étiquettes, elles se rangent ensemble dans
#  l'ordre des barres, ``section._ranger_libelles`` ; la mutation est ce rangement éteint — chaque libellé à la hauteur de
#  sa barre —, dans la même coupe tassée puis dans une dalle de 12 cm à sa taille)
vrai_min, vrai_rang = dict(N.COUPE_MIN), SEC._ranger_libelles
serree = cas((["type"], "predalle"), (["h"], 45), (S0 + ["My_inf"], 20), (S0 + ["Mx_sup"], 6), (S0 + ["V"], 30), (F("sup_x") + ["+"], 1))
mince = cas((["type"], "predalle"), (["h"], 12), (S0 + ["My_inf"], 20), (S0 + ["Mx_sup"], 6), (S0 + ["V"], 30), (F("sup_x") + ["+"], 1))
N.COUPE_MIN.update({1: (40.0, 0.0), 2: (80.0, 0.0)})
try:
    ch_, _ = chevauchements_coupe(serree, 3)
finally:
    N.COUPE_MIN.clear()
    N.COUPE_MIN.update(vrai_min)
chk("une coupe tassée sous ses observations (COUPE_MIN trop petit) : ses étiquettes, rangées ensemble, ne se chevauchent pas", not ch_, ch_[:3])
SEC._ranger_libelles = lambda libelles, bas, haut: [y for y, *_h in libelles]
try:
    muets = [chevauchements_coupe(c_, 0)[0] for c_ in (serree, mince)]
finally:
    SEC._ranger_libelles = vrai_rang
chk("mutation · le rangement des libellés éteint (chacun à la hauteur de sa barre) : ils se chevauchent — le contrôle rougit",
    all(muets), [m_[:2] for m_ in muets])
# le dernier recours : des observations trop longues pour le panneau passent en fin de planche ; la planche qui déborde
# alors se POURSUIT sur une page suivante (« Section A (suite) »), en deux colonnes — et la garde compte ses pages : le
# sommaire annonce chaque section à sa page. MUTATION : sans la suite (``planche_suite`` faux, le kit d'avant), la planche
# déborde — le contrôle rougit.
long_ = cas((["type"], "predalle"), (["h"], 40), (F("inf_y") + ["+"], 1), (S0 + ["My_inf"], 30), (S0 + ["Mx_sup"], 8),
            (S0 + ["V"], 40), (["sections", "+"], 1), (["sections", 1, "My_inf"], 12))
vrai_obs = N.observations
N.observations = lambda d, r, i: vrai_obs(d, r, i) * (3 if i == 0 else 1)
try:
    _pl, _gl = [], []
    d_ = construire(long_, _pl, _gl)
    d_m = construire(long_, suite=False)
finally:
    N.observations = vrai_obs
_compte = {}
for nom_, suite_, n_ in _pl:
    _compte[nom_] = _compte.get(nom_, 0) + 1
chk(f"des observations trop longues : en fin de planche (la section A seule) ; la planche qui déborde alors se poursuit sur "
    f"une page suivante, en DEUX colonnes ({_compte.get('Dalle 1 — Section A')} pages pour la section A), le sommaire compte "
    "ses pages, rien ne déborde ; mutation — sans la suite, la planche déborde : le contrôle rougit",
    not d_.warnings and d_.replis == 1 and _compte.get("Dalle 1 — Section A", 0) >= 2 and all(n_ == 2 for _, _, n_ in _pl)
    and [s_ for _, s_, _ in _pl].count(True) == sum(_compte.values()) - len(_compte) and dict(_gl) == _compte
    and bool(d_m.warnings), (d_.warnings, d_.replis, _pl, _gl, d_m.warnings))

# ---------------------------------------------------------------- 5 bis. les deux RETOUCHES du propriétaire (13/11/2026)
# « Je préférais l'ancienne note » : la planche neuve de DAL6 est retirée (le propriétaire parlait de la colonne des
# résultats de l'écran — DAL8) ; deux retouches seulement, MESURÉES sur ce que les planches dessinent :
# - le symbole d'une ligne « Moment inférieur Y  M_y,inf  35,0 kNm » collé à sa valeur (le kit le posait au milieu de la
#   colonne : N.SYMBOLE_COLLE → Style.sym_col_v) ;
# - chaque ligne de l'accolade « A_s,min = max { … } » avec son « = » à côté de son calcul (le kit les alignait tous :
#   N.EGALITES_ALIGNEES → Style.cases_align).
import ndc_pdf.kit as KIT  # noqa: E402
import ndc_pdf.mathx as MX  # noqa: E402
S_KV = N._style().s_kv          # le corps des lignes clé-valeur des vérifications (le panneau de gauche : 7,6 pt)


def retouches(etat):
    """Mesurées sur le dessin des planches d'une note : (l'écart, en pt, entre le symbole et la valeur de chaque ligne
    clé-valeur des vérifications ; pour chaque accolade, les abscisses du premier « = » de chacune de ses lignes)."""
    syms, valeurs, accolades, pile, page = [], [], [], [], [0]
    vrai_sym, vrai_t, vrai_draw, vrai_page = KIT.sym, KIT.Doc.t, MX.draw, KIT.Doc.new_page

    def page_(self, *a, **k):                       # (une planche par page : la ligne et sa valeur sur la MÊME page)
        page[0] += 1
        return vrai_page(self, *a, **k)

    def sym_(d, x, y, s, ms, size, align="left"):
        w = vrai_sym(d, x, y, s, ms, size, align)
        if s and abs(size - S_KV) < 1e-6:
            syms.append((page[0], round(y, 2), x + w))
        return w

    def t_(self, x, y, s, f, size, col, align="left", track=0.0):
        if align == "right" and abs(size - S_KV) < 1e-6:
            valeurs.append((page[0], round(y, 2), x - self.w(s, f, size)))
        return vrai_t(self, x, y, s, f, size, col, align, track)

    def draw_(c, n, x, y, st, size):
        if isinstance(n, MX.Cases):
            pile.append({})
            try:
                return vrai_draw(c, n, x, y, st, size)
            finally:
                lignes = pile.pop()
                accolades.append([min(xs) for _, xs in sorted(lignes.items())])
        if pile and isinstance(n, MX.Run) and n.text == "=":
            pile[-1].setdefault(round(y, 2), []).append(x)
        return vrai_draw(c, n, x, y, st, size)
    KIT.sym, KIT.Doc.t, MX.draw, KIT.Doc.new_page = sym_, t_, draw_, page_
    try:
        construire(etat)
    finally:
        KIT.sym, KIT.Doc.t, MX.draw, KIT.Doc.new_page = vrai_sym, vrai_t, vrai_draw, vrai_page
    ecarts_ = []
    for pg, y, fin in syms:
        debuts = [x for p_, yy, x in valeurs if p_ == pg and yy == y and x >= fin - 0.5]
        if debuts:
            ecarts_.append(round(min(debuts) - fin, 2))
    return ecarts_, accolades


def bilan_retouches():
    """(les écarts symbole → valeur de tous les cas, les accolades dont les « = » sont alignés, nombre d'accolades)."""
    tous, alignees, n_acc = [], [], 0
    for nom, e in CAS.items():
        ec, acc = retouches(e)
        tous += [(nom, x) for x in ec]
        for xs in acc:
            n_acc += 1
            if len(xs) >= 2 and max(xs) - min(xs) < 2.0:
                alignees.append((nom, [round(x, 1) for x in xs]))
    return tous, alignees, n_acc


ecarts_sv, alignees, n_acc = bilan_retouches()
loin = [x for x in ecarts_sv if not 4.0 <= x[1] <= 12.0]
chk(f"retouche 1 : le symbole de chaque ligne « Moment inférieur Y  M_y,inf  35,0 kNm » (et τ_adm,I) est COLLÉ à sa valeur — "
    f"{len(ecarts_sv)} lignes, de 4 à 12 pt entre le symbole et la valeur (le kit en laissait 60 et plus)",
    len(ecarts_sv) >= 100 and not loin, loin[:3])
chk(f"retouche 2 : dans l'accolade « A_s,min = max {{ … }} », chaque « = » suit son calcul — {n_acc} accolades, aucune dont "
    "les « = » sont alignés", n_acc >= 100 and not alignees, alignees[:2])
vrai_sc, vrai_ea = N.SYMBOLE_COLLE, N.EGALITES_ALIGNEES
N.SYMBOLE_COLLE, N.EGALITES_ALIGNEES = 0.52, True                 # le kit tel quel
try:
    m_sv, m_al, _ = bilan_retouches()
finally:
    N.SYMBOLE_COLLE, N.EGALITES_ALIGNEES = vrai_sc, vrai_ea
chk("mutation · le kit tel quel (symbole au milieu de la colonne, « = » alignés) : les deux contrôles rougissent",
    any(not 4.0 <= x[1] <= 12.0 for x in m_sv) and bool(m_al), (m_sv[:2], m_al[:1]))
from api_web import note_poutre as NP_  # noqa: E402
from ndc_pdf.styles import Encre as ENCRE_  # noqa: E402
# (31/12/2026 — la suite SUIT : la note des poutres prend les deux retouches de la dalle, « toutes nos règles de jeu doivent être
#  aussi appliquées dans poutre », charte E15 ; elle les LIT dans note_dalle, sans les recopier. Le kit, lui, garde les siennes)
chk("… la note des poutres a les deux mêmes retouches, lues dans celle de la dalle ; le kit garde sa mise en page (symbole à "
    "52 % de la colonne, « = » alignés)",
    [(x.sym_col_v, x.cases_align) for x in (N._style(), NP_._style(), ENCRE_())] == [(1.0, False), (1.0, False), (0.52, True)], "")


# ---------------------------------------------------------------- 6. le PDF, lu par pdftotext ; le routeur
e = CAS["deux dalles : CSP puis prédalle"]
octets = N.pdf(e, {"nom_projet": "Chantier Essai", "partie": "Dalles"})
n_pages = octets.count(b"/Type /Page\n") + octets.count(b"/Type /Page ") + octets.count(b"/Type /Page>")
chk("la note est un PDF : la garde et une planche par section (1 + 3 pages)", octets[:5] == b"%PDF-" and n_pages == 4, (octets[:8], n_pages))
tmp = tempfile.mkdtemp()
with open(os.path.join(tmp, "n.pdf"), "wb") as f:
    f.write(octets)
txt = subprocess.run(["pdftotext", "-layout", os.path.join(tmp, "n.pdf"), "-"], capture_output=True, text=True).stdout
shutil.rmtree(tmp, ignore_errors=True)
d0, d1 = e["dalles"]
g0 = P._calculer(d0)["sections"][0]["grandeurs"]
g1 = P._calculer(d1)["sections"][0]["grandeurs"]
attendus = [f"{d0['nom']} — Section A", f"{d1['nom']} — Section A", f"{d1['nom']} — Section B", "Chantier Essai",
            f"{ND.fn(g0['As_req_inf_y'], 0)} mm", f"{ND.fn(g1['d_inf_x'], 1)} cm", "dont prédalle préf.", "OBSERVATIONS",
            "VÉRIFIÉ"]
manque = [a for a in attendus if a not in txt]
chk("pdftotext lit dans la note le nom de chaque dalle et de chaque section, le chantier, des chiffres de l'écran (A_s,req, d), "
    "la peau de la prédalle et ses observations", not manque, manque)

r = json.loads(R.traiter(json.dumps({"module": "dalle", "action": "telecharger", "etat": e, "quoi": "note_pdf",
                                     "infos": {"nom": "Plancher <R+1>", "chantier": "", "indice": "B", "date": "10/11/2026"}})))
f = r.get("fichier") or {}
chk("le routeur rend la note en base 64, nommée d'après la note (nom de fichier sûr)",
    r["ok"] and f.get("type") == "application/pdf" and base64.b64decode(f.get("base64", ""))[:5] == b"%PDF-"
    and f.get("nom") == "Note de calcul - Plancher -R+1.pdf", (r.get("erreur"), f.get("nom")))
r = json.loads(R.traiter(json.dumps({"module": "dalle", "action": "telecharger", "etat": e, "quoi": "autre"})))
chk("un autre fichier que la note est refusé avec un message", not r["ok"] and "inconnu" in r["erreur"], r)
ancienne = copy.deepcopy(CAS["CSP · treillis + renforts, renfort secondaire empilé (S3)"])
ancienne["version"] = 2
ancienne["dalles"][0]["empilement"] = False
r = json.loads(R.traiter(json.dumps({"module": "dalle", "action": "telecharger", "etat": ancienne, "quoi": "note_pdf"})))
chk("une note d'avant (l'option « empilement » d'alors, l'avis d'ouverture) fait sa note, nappes empilées",
    r["ok"] and base64.b64decode(r["fichier"]["base64"])[:5] == b"%PDF-", r.get("erreur"))
captures = os.environ.get("NOTE_DALLE_CAPTURES")
if captures:                                          # les PDF des cas, à regarder (scratchpad de l'agent)
    os.makedirs(captures, exist_ok=True)
    for nom in ("deux dalles : CSP puis prédalle", nom_s3, "Prédalle · peau de 4 cm, base Ø16 qui en sort",
                "CSP · acier excessif (Ø40/100 en bas)", "CSP · trois renforts sur une face (n barres, barres, treillis)"):
        with open(os.path.join(captures, re.sub(r"[^\w]+", "_", nom)[:60] + ".pdf"), "wb") as f:
            f.write(N.pdf(CAS[nom], {"nom_projet": nom}))

# ---------------------------------------------------------------- 7. le lecteur des fichiers de l'ancienne application est retiré
# (28/12/2026, migration, étape 4 — la suite SUIT : deux contrôles relisaient les valeurs traduites par beton/dalle/fichier.lire,
#  le lecteur des fichiers de l'ancienne application, retiré sur décision du propriétaire. 29/12/2026, étape 5 : la
#  traduction N.valeurs est retirée à son tour, avec le second calcul qu'elle alimentait — § 1.)
chk("le lecteur des fichiers de l'ancienne application n'existe plus (beton/dalle/fichier.py, beton/predalle/fichier.py)",
    not os.path.exists(os.path.join(RACINE, "beton", "dalle", "fichier.py"))
    and not os.path.exists(os.path.join(RACINE, "beton", "predalle", "fichier.py")))

# ---------------------------------------------------------------- 8. MUTATIONS : chaque complément est gardé
def mutation(nom, appliquer, controle):
    """Applique ``appliquer()`` (qui rend la fonction de retour arrière), joue ``controle()`` (vrai = le contrôle passe) :
    la mutation doit le faire rougir."""
    retour = appliquer()
    try:
        try:
            passe = controle()
        except ValueError:
            passe = False
    finally:
        retour()
    chk(f"mutation · {nom} : le contrôle rougit", not passe)


def remplace(mod, nom, valeur):
    vrai = getattr(mod, nom)
    setattr(mod, nom, valeur)
    return lambda: setattr(mod, nom, vrai)


# (29/12/2026, migration, étape 5 — la suite SUIT : quatre mutations déréglaient la TRADUCTION vers le second calcul ou
#  son générateur — un axe décalé dans N.valeurs, une planche perdue par _collecter_resultats, POS.axes sans l'empilement,
#  N.ecarts rendu muet. Traduction, générateur et comparaison sont retirés ; les mêmes fautes se font maintenant sur la
#  planche, la table des noms, le calcul et l'empilement, et les mêmes contrôles doivent les voir.)
def decale(s, rs):
    R_ = VRAIE_PLANCHE(s, rs)
    R_["dirs"]["y"]["di"] += 0.5
    return R_


def calcul_tronque(d):
    r = VRAI_CALCUL(d)
    r["sections"] = r["sections"][:-1]
    return r


VRAIE_PLANCHE, VRAI_CALCUL = N.planche, P._calculer
nom_m = "CSP · M_y,inf = 28 (treillis par défaut)"
mutation("une hauteur utile décalée (d inf. Y + 0,5 cm dans la planche) → le contrôle du calcul unique",
         lambda: remplace(N, "planche", decale), lambda: not ecarts_parite(CAS[nom_m]))
mutation("une grandeur mal nommée dans la table (h_u,min lue sur h_min) → le contrôle du calcul unique",
         lambda: remplace(N, "NOMS_PLANCHE", {**N.NOMS_PLANCHE, "hmin": "h_min"}), lambda: not ecarts_parite(CAS[nom_m]))
mutation("une section oubliée par le calcul (la dernière perdue) → la note est refusée",
         lambda: remplace(P, "_calculer", calcul_tronque), lambda: bool(N.resultats(CAS["CSP · trois sections"])))
mutation("l'empilement retiré (chaque couche à la position du moteur seul, nappes au même niveau) → les axes de S3",
         lambda: remplace(POS, "empilee", lambda d, s, f, j: False),
         lambda: [c["e"] for c in planche(nom_s3)[1]["R"]["dirs"]["x"]["geo_inf"]["couches"]] == [5.5, 6.0])
mutation("S5 retiré (le lit de contact réduit à la base principale : la nappe secondaire au travers du renfort Ø25) → le calcul, la "
         "planche, la coupe et le PDF de la note S5 disent 4,5 / 15,5 cm / 430 mm²",
         lambda: remplace(POS, "lit_contact", lambda d, s, cote: [0]), lambda: s5_bout_en_bout()[0])
mutation("l'état de l'écran retiré (« Vérifié » sans effort)",
         lambda: remplace(N, "etat_label", lambda rs: "Vérifié"),
         lambda: planche("CSP neuve (sans effort)")[0]["etat"] == N.ETAT_INCOMPLET)
mutation("les positions réelles retirées de la coupe (le kit dessine ses axes de calcul)",
         lambda: remplace(N, "_niveaux_reels", lambda coupe, R_, rs: None),
         lambda: coupe_juste(nom_s3))
mutation("le verdict de l'acier excessif retiré", lambda: remplace(N, "_verdict_site", lambda v_pdf, v, rs: None),
         lambda: "acier excessif" in planche("CSP · acier excessif (Ø40/100 en bas)")[0]["verifs"][1]["verdicts"][0]["texte"])
mutation("les observations retirées", lambda: remplace(N, "observations", lambda d, r, i: []),
         lambda: "Non vérifiés" in " ".join(N.observations_de(planche("Prédalle · neuve sollicitée")[0])))

# ---------------------------------------------------------------- 9. comme dans le NAVIGATEUR (et ce que la note charge de plus que celle de la poutre)
SONDE = r"""
import builtins, json, os, sys
RACINE, STUB = {racine!r}, {stub!r}
sys.path.insert(0, STUB); sys.path.insert(1, RACINE); os.chdir(RACINE)
class Refus:
    def find_spec(self, name, path=None, target=None):
        racine = name.split(".")[0]
        if racine in ("fontTools", "_rl_accel", "rl_accel", "streamlit", "numpy", "matplotlib") or name == "reportlab.lib._rl_accel":
            raise ImportError("refusé dans le navigateur : " + name)
sys.meta_path.insert(0, Refus())
lus = set(); _open = builtins.open
def espion(f, *a, **k):
    try: lus.add(os.path.abspath(f))
    except Exception: pass
    return _open(f, *a, **k)
builtins.open = espion
QUOI = {quoi!r}
if QUOI == "poutre":
    from api_web import poutre as P, note_poutre as NP
    etat = P.nouvel_etat()
    for ch, v in ((["sections", 0, "M_inf"], 120), (["sections", 0, "V"], 80), (["sections", 0, "inf", "+"], 1), (["sections", 0, "etriers", "+"], "epingle"),
                  (["sections", "+"], 1), (["sections", 1, "M_sup"], 90), (["sections", 0, "laterales", "n"], 1)):
        P.modifier(etat, ch, v)
    P.gerer_elements(etat, "dupliquer")
    o = NP.fichier(etat, {{"nom": "relevé"}})
else:
    from api_web import dalle as P, note_dalle as N
    etat = P.nouvel_etat()
    for ch, v in ((["sections", 0, "My_inf"], 28), (["sections", 0, "Mx_sup"], 12), (["sections", 0, "V"], 60), (["enrobage"], 0),
                  (["sections", 0, "faces", "inf_x", "couches", "+"], 1), (["sections", 0, "faces", "inf_x", "couches", 1, "type"], "barres"),
                  (["sections", 0, "nappes", "sup", "treillis"], "8/10/100/150"), (["sections", "+"], 1), (["sections", 1, "My_sup"], 30)):
        assert P.modifier(etat, ch, v) is None, ch
    P.gerer_elements(etat, "ajouter")
    for ch, v in ((["type"], "predalle"), (["sections", 0, "My_inf"], 22), (["sections", 0, "faces", "inf_y", "couches", "+"], 1)):
        assert P.modifier(etat, ch, v) is None, ch
    o = N.fichier(etat, {{"nom": "relevé", "chantier": "Essai", "indice": "B"}})
import base64, PIL, reportlab
assert base64.b64decode(o["base64"])[:5] == b"%PDF-"
base = os.path.dirname(os.path.dirname(os.path.abspath(reportlab.__file__)))
mods = {{os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}}
rl = sorted(os.path.relpath(f, base) for f in mods | lus if f.startswith(os.path.join(base, "reportlab") + os.sep) and not f.endswith(".pyc"))
depot = sorted(os.path.relpath(f, RACINE) for f in mods | lus if f.startswith(RACINE + os.sep) and not f.startswith(STUB) and "__pycache__" not in f)
polices = sorted(os.path.basename(f) for f in lus if f.lower().endswith((".ttf", ".otf", ".afm", ".pfb")))
print(json.dumps({{"pdf": True, "pil": PIL.__file__, "fonttools": "fontTools" in sys.modules, "reportlab": rl, "depot": depot,
                  "polices": polices, "interdits": sorted(m for m in sys.modules if m.split(".")[0] in ("streamlit", "numpy", "matplotlib", "fontTools"))}}))
"""
sys.path.insert(0, os.path.join(RACINE, "site", "web"))
import constantes_site as K  # noqa: E402  (les listes du générateur, site/web/constantes_site.py : sans charger construire.py, qui lit tous les modules)


def sonde(quoi):
    tmp_ = tempfile.mkdtemp()
    for f_ in K.NOTE_POLICES:
        shutil.copy(os.path.join(RACINE, "ndc_pdf", "fonts", f_), tmp_)
    p_ = subprocess.run([sys.executable, "-c", SONDE.format(racine=RACINE, stub=K.NOTE_SOURCES, quoi=quoi)],
                        capture_output=True, text=True, cwd=RACINE, env={**os.environ, "NDC_FONT_DIR": tmp_})
    shutil.rmtree(tmp_, ignore_errors=True)
    try:
        return json.loads(p_.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return {"erreur": p_.stderr[-800:]}


s_d, s_p = sonde("dalle"), sonde("poutre")
chk("comme dans le navigateur (fontTools, accélérateurs C, streamlit, numpy, matplotlib refusés ; Pillow factice ; les seules "
    "polices du paquet) : la note de la dalle se fait, CSP et prédalle", s_d.get("pdf") is True and s_d.get("fonttools") is False
    and s_d.get("pil", "").startswith(K.NOTE_SOURCES) and not s_d.get("interdits") and set(s_d.get("polices", [])) <= set(K.NOTE_POLICES),
    s_d.get("erreur") or s_d)
en_plus = sorted(set(s_d.get("depot", [])) - set(s_p.get("depot", [])))
hors_paquets = [f_ for f_ in en_plus if f_.split(os.sep)[0] not in K.PAQUETS_ENTIERS + ("ndc_pdf",)]
rl_plus = sorted(set(s_d.get("reportlab", [])) - set(s_p.get("reportlab", [])))
print("     · fichiers du dépôt chargés en plus de la note de la poutre, hors des paquets entiers du moteur :", hors_paquets)
print("     · fichiers de reportlab en plus :", rl_plus)
print("     · polices lues :", s_d.get("polices"))
# (29/12/2026, migration, étape 5 — la suite SUIT : la seconde table des treillis, modules/treillis.py, puis le second
#  calcul, modules/export_pdf_dalle.py, sont retirés — la note lit le moteur, qui est dans le paquet du moteur ; il ne reste
#  donc AUCUN fichier à ajouter au paquet de la note)
chk("ce que la note de la dalle charge de plus que celle de la poutre, hors des paquets du moteur : rien, et aucun "
    "fichier de reportlab de plus", hors_paquets == [] and not rl_plus, (hors_paquets, rl_plus))

# ---------------------------------------------------------------- ce que les suites d'ÉCRAN contrôlaient de la note
# (28/12/2026, migration vers le seul site, étape 3) tests/test_dalle_bidir.py (§ 3 et 3b) et tests/test_predalle.py (§ 4)
# pilotaient les écrans Streamlit de la dalle et de la prédalle et lisaient la note sortie de leur bouton. Les écrans sont
# retirés ; ces contrôles portaient sur la PLANCHE, que le site imprime par le même kit : ils sont rejoués ici sur la note du
# site, sous leurs noms — avec les chiffres du site (ses nappes se croisent : décision du 09/11/2026). (La comptabilité des
# contrôles du retrait les avait trouvés sans équivalent : docs/site/mesures/2026-12-27_retrait_streamlit.md, § G.)
# Non rejoués, parce que la note du site ne les connaît pas : « garde + UNE planche par section » d'une prédalle (sa planche
# se poursuit sur une page de suite, contrôlé plus haut), son titre « Prédalle 1 » (le site imprime le nom donné à la dalle),
# le coulé en place négatif (refusé dès la saisie : tests/test_predalle_moteur.py), l'ancien format « v1 » de l'écran.
import pymupdf  # noqa: E402

BLOCS_NOTE = ("Vérification de la hauteur", "Armatures inférieures — direction principale",
              "Armatures inférieures — direction secondaire", "Armatures supérieures — direction principale",
              "Armatures supérieures — direction secondaire", "Vérification de l'effort tranchant")


def planches_lues(etat):
    """(la note du site ouverte par pymupdf, le texte de ses planches à la suite)."""
    doc_ = pymupdf.open(stream=N.pdf(etat, {"nom_projet": "Essai"}), filetype="pdf")
    return doc_, "\n".join(doc_[i_].get_text() for i_ in range(1, doc_.page_count))


def en_ordre(texte, morceaux):
    """Chaque morceau est dans le texte, et ils s'y suivent dans cet ordre."""
    places = [texte.find(m_) for m_ in morceaux]
    return places[0] >= 0 and all(a_ < b_ for a_, b_ in zip(places, places[1:]))


quatre = cas((S0 + ["Mx_inf"], 28), (S0 + ["My_inf"], 35), (S0 + ["My_sup"], 9), (S0 + ["Mx_sup"], 12), (S0 + ["V"], 60))
doc_q, t_q = planches_lues(quatre)
chk("génération PDF sans exception", doc_q.page_count >= 2, doc_q.page_count)
chk("garde + UNE planche par section (v2.1)", doc_q.page_count == 2, doc_q.page_count)
chk("garde en portrait, planche en paysage",
    doc_q[0].rect.height > doc_q[0].rect.width and doc_q[1].rect.width > doc_q[1].rect.height, (doc_q[0].rect, doc_q[1].rect))
chk("ordre : hauteur, inf P, inf S, sup P, sup S, tranchant", en_ordre(t_q, BLOCS_NOTE), [t_q.find(b_) for b_ in BLOCS_NOTE])
chk("titres sans lettre — elle vit dans les libellés de moments (Y avant X)", "direction Y (principale)" not in t_q
    and en_ordre(t_q, ("Moment inférieur Y", "Moment inférieur X", "Moment supérieur Y", "Moment supérieur X")))
chk("les 4 moments et V max sur la planche", all(v_ in t_q for v_ in ("28,0", "12,0", "35,0", "9,0", "60,0")))
chk("coupe : bande de 1,00 m", "bande = 1,00 m" in t_q)
chk("directions différentes : deux schémas titrés par direction",
    "Direction principale : Y" in t_q and "Direction secondaire : X" in t_q and "filants : dir. X" in t_q)
# (« adm,I » qui n'est pas le début de « adm,II », « adm,III » ou « adm,IV » : le contrôle d'origine cherchait « adm,I »
# seul, et l'aurait trouvé dans les trois autres — vu à la contre-épreuve des contrôles relogés, 28/12/2026)
ADM_I = re.compile(r"adm,I(?![IV])")
chk("tranchant SANS étriers : τ contre τ_adm,I seulement", ADM_I.search(t_q) is not None and "adm,II" not in t_q
    and "Étrier" not in t_q and "Pas théorique" not in t_q)
g_q = P._calculer(quatre["dalles"][0])["sections"][0]["grandeurs"]
as_p, as_s = ND.fn(g_q["As_req_inf_y"], 0), ND.fn(g_q["As_req_inf_x"], 0)
chk(f"Aₛ,req indépendants dans la note ({as_p} principale / {as_s} secondaire)", as_p != as_s and f"= {as_p} mm" in t_q
    and f"= {as_s} mm" in t_q, (as_p, as_s))
chk("échelle NORMALISÉE, juste sur l'A4 (1:25, plus de 1:21)", "éch. horiz. 1:25" in t_q)
_doc, t_u = planches_lues(cas((F("inf_x") + [0, "dist"], "3,5"), (F("sup_x") + [0, "dist"], "3,5"), base=quatre))
chk("directions identiques : un seul schéma combiné", "Directions Y et X (identiques)" in t_u and "Direction secondaire" not in t_u)
_doc, t_x = planches_lues(cas((["dir_principale"], "X"), base=quatre))
chk("X principale aussi dans la note (moments X avant Y, schémas retitrés)",
    en_ordre(t_x, ("Moment inférieur X", "Moment inférieur Y")) and "Direction principale : X" in t_x and "Direction secondaire : Y" in t_x)

pre_q = cas((["type"], "predalle"), (["h"], 22), (S0 + ["Mx_inf"], 30), (S0 + ["My_inf"], 30), (S0 + ["Mx_sup"], 12),
            (S0 + ["My_sup"], 9), (S0 + ["V"], 60), (F("inf_y") + ["+"], 1), (F("inf_y") + [1, "n"], 3), (F("inf_y") + [1, "d"], 12))
doc_p, t_p = planches_lues(pre_q)
chk("génération PDF sans exception", doc_p.page_count >= 2 and pre_q["dalles"][0]["h_pre"] == 6.0
    and pre_q["dalles"][0]["sections"][0]["faces"]["inf_y"]["couches"][1]["type"] == "n_barres", doc_p.page_count)
chk("DIMENSIONS : dont prédalle préf. 6 cm / dont coulé en place 16 cm",
    re.search(r"dont prédalle préf\.\s*6 cm\s*dont coulé en place\s*16 cm", t_p) is not None)
chk("coupe : « prédalle : 6 cm » écrit DANS la zone teintée des deux schémas, et le pied détaille préfabriqué / coulé",
    doc_p[1].get_text().count("prédalle : 6 cm") == 2 and "prédalle préf. : 6 cm · coulé en place : 16 cm" in t_p,
    doc_p[1].get_text().count("prédalle : 6 cm"))
chk("ordre de la note inchangé (hauteur, inf P, inf S, sup P, sup S, tranchant)", en_ordre(t_p, BLOCS_NOTE),
    [t_p.find(b_) for b_ in BLOCS_NOTE])
g_p = P._calculer(pre_q["dalles"][0])["sections"][0]["grandeurs"]
d_pp, d_ps = ND.fn(g_p["d_inf_y"], 1), ND.fn(g_p["d_inf_x"], 1)
chk(f"chaque direction garde SON d dans la note ({d_pp} principale / {d_ps} secondaire)", d_pp != d_ps and f"{d_pp} cm" in t_p
    and f"{d_ps} cm" in t_p, (d_pp, d_ps))
chk("les deux schémas titrés (directions différentes par construction)",
    "Direction principale : Y" in t_p and "Direction secondaire : X" in t_p and "identiques" not in t_p)
chk("renfort « 3 Ø12 » dans la note", "+ 3 Ø12" in t_p and "Inf. Y : 3 Ø12" in t_p)
chk("tranchant sans étriers (τ_adm,I)", ADM_I.search(t_p) is not None and "adm,II" not in t_p and "Étrier" not in t_p)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
