# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Cornières d'appui » sur le site, au GABARIT A3 des notes acier (lot NA4, décisions du
propriétaire du 12/12/2026 ; acier/corniere/note_a3*.py, developpement.py ; api_web/note_corniere.py — l'écran y arrive
par api_web/corniere.telecharger), vérifiée en Python ordinaire, SANS l'écran du module : l'état de la note du site est
construit par le moteur (nouvelle cornière + modifications), {"version": 2, "cornieres": [...]}.

- TOUTE la note en un PDF A3 paysage : la garde du gabarit (projet, partie, date, indice ; le sommaire : le titre et la
  page de chaque cornière, sans légende) puis, par cornière, ses pages de calcul et son PLAN DE PRINCIPE, dans l'ordre
  de la liste, sur 18 états : A historique, A équilibre, B avec Y = 85 et Y = 45, ailes inégales (150 puis 100
  horizontal), petite (L 40×40×4), grosse (L 250×250×35, équilibre, quatre ancrages), deux cornières dans une note (A
  avec largeur d'appui, B retournée), la garde (ancrage bas), une note v1 relue, l'ELU (R = 60 saisie à l'ELU), une
  poutre en A (160/120) et une en B, un boulon traversant à deux rondelles, un entraxe saisi (80), une note ELS + ELU,
  le pivot haut ;
- PARITÉ avec le moteur de l'écran (``moteur.verifier``), cornière par cornière, par pdftotext : le BANDEAU (statut,
  η max par la règle de l'écran, la vérification dimensionnante et sa combinaison, la pose, le mode, l'état limite, sur
  sa ligne) et ses trois lignes de DONNÉES (la cornière ; n × type Ø d, profondeur, rondelles, Y ± dy, entraxe et e1,
  support voile ou poutre ; R et son état limite, L, X ± dx, a) ; chaque vérification (son titre, son taux, son statut
  à son titre et au récapitulatif : OK / NON OK, ou « hors verdict » pour un maximum du congé de la méthode
  historique, comme à l'écran) ; M1 à M4,
  H, N et V par ancrage (ELS et ELU à l'ELS ; à l'ELU les seules NELU et VELU, rien d'inventé pour l'ELS) ; chaque
  RÉSULTAT des formules du moteur ; les limites ; chaque avertissement du moteur nommé dans la conclusion ; les
  hypothèses COURTES (six au plus, un budget de caractères) ; la référence de fy (l'ANB, jamais le tableau 3.1 de
  l'EN) ; le plan de principe (son échelle, son cartouche) sur sa page ;
- chaque FORMULE du moteur (acier/corniere/formules.py) ré-évaluée deux fois, sur tous les blocs de tous les états ;
- l'IDENTIFICATION : la note du site (chantier et nom PIÉGÉS — accents, guillemets, « & », tiret long —, indice « C »,
  date) dans la garde et dans l'en-tête de chaque page, jamais « indice 0 » ni « indice A » ; le nom du fichier ;
- les REFUS : une cornière hors domaine, une note sans cornière, une note qui déborde de sa mise en page ;
- les mots de l'écran : les titres des vérifications sont la COPIE NOMMÉE de ``api_web/corniere.COURTS`` et ``AILES`` ;
- COMME DANS LE NAVIGATEUR (sonde calquée sur celle du paquet de la note, site/web/construire._SONDE_NOTE) : sans
  fontTools ni accélérateurs C, avec le Pillow factice et les seules polices du paquet, la note se fait, son texte est
  celui de CPython, et les fichiers du dépôt qu'elle charge en plus de l'écran sont ceux que ``note_corniere.FICHIERS``
  déclare ;
- MUTATIONS (chacune doit faire rougir un contrôle) : une cornière oubliée, une donnée non transmise au moteur (la
  tolérance dy), le mode mal nommé, un gabarit de formule faux, l'indice de la note perdu, l'η max du bandeau pris sur
  une autre vérification, un avertissement du moteur tu, les hypothèses en prose longue, les rondelles non imprimées,
  la référence de fy remise sur le tableau 3.1 de l'EN, le plan de principe absent, le maximum du congé jugé (historique :
  « hors verdict » perdu).

Le gabarit lui-même (colonne grise en page 1, pages, tailles, chevauchements, chaque ligne du développement imprimée) :
tests/test_note_a3.py § 10 ; les valeurs remplacées : tests/test_note_a3_substitutions.py ; la relecture :
tests/test_note_a3_relecture.py.

    python3 tests/test_note_corniere.py
"""
import base64
import copy
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import zipfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

import note_cas_outils as O  # noqa: E402
from acier.corniere import developpement as DV  # noqa: E402
from acier.corniere import entree as E  # noqa: E402
from acier.corniere import formules as FO  # noqa: E402
from acier.corniere import moteur as MO  # noqa: E402
from acier.corniere import note_a3 as NT  # noqa: E402
from acier.corniere import note_a3_textes as TX  # noqa: E402
from acier.corniere import developpement_sections as DS  # noqa: E402
from acier.corniere import note_a3_sections as SE  # noqa: E402
from acier.note_a3 import recapitulatif as RC  # noqa: E402
from acier.note_a3 import sans_taux as ST  # noqa: E402
from acier.formats import F, f0  # noqa: E402
from acier.note_a3 import developpement as D  # noqa: E402
from acier.note_a3.taux import pct_vu  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import corniere as COR  # noqa: E402
from api_web import note_corniere as NC  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def corniere(**kw):
    c = MO.nouvelle_corniere()
    c.update(kw)
    return c


def etat(*cs):
    return {"version": 2, "cornieres": [copy.deepcopy(c) for c in cs], "actif": 0}


ETATS = {
    "A historique (cornière neuve)": etat(corniere()),
    "A équilibre": etat(corniere(nom="Équilibre", mode="equilibre")),
    "B, Y = 85": etat(corniere(nom="Retournée", configuration="B")),
    "B, Y = 45 (cas de contrôle retourné, sans jeu)": etat(corniere(nom="Retournée basse", configuration="B", Y=45, dy=0, dx=0, R=42.76)),
    "inégale L 150×100×12, 150 horizontal": etat(corniere(nom="Inégale 150", profil="L 150x100x12", Y=65)),
    "inégale L 150×100×12, 100 horizontal": etat(corniere(nom="Inégale 100", profil="L 150x100x12", aile_horizontale="B", Y=115, X=60, dx=15)),
    "petite L 40×40×4": etat(corniere(nom="Petite", profil="L 40x40x4", X=25, dx=5, Y=28, dy=2, d=8, R=4, L=200, n=2)),
    "grosse L 250×250×35, équilibre, quatre ancrages": etat(corniere(nom="Grosse", profil="L 250x250x35", X=150, dx=30, Y=180, dy=15, d=24, R=200, L=600,
                                                                 n=4, mode="equilibre")),
    "deux cornières (A avec a = 100, B avec u_V = 0 et c = 10)": etat(corniere(nom="Appui A", a=100),
                                                                     corniere(nom="Appui B", configuration="B", uV=0, yc=10, dx=0, dy=0)),
    "garde : ancrage bas, cas de contrôle, R_ELU saisie": etat(corniere(nom="Garde", Y=40, dy=0, dx=0, R=42.76, R_ELU=68.9)),
    "note v1 relue (modèle lame), saisie libre": etat({"nom": "Ancienne", "standard": False, "A": 100, "B": 100, "t": 10, "V": 20, "e": 50}),
    # révision § 9 : l'état limite, le support, l'ancrage
    "ELU, R = 60 saisie à l'ELU (A historique)": etat(corniere(nom="ELU 60", etat_limite="ELU", R=60)),
    "poutre A (160 au-dessus, 120 au-dessous)": etat(corniere(nom="Poutre A", support="poutre", support_haut=160, support_bas=120)),
    "poutre B (Y = 45, sans jeu dy)": etat(corniere(nom="Poutre B", configuration="B", support="poutre", support_haut=160, support_bas=150, Y=45, dy=0)),
    "boulon traversant, deux rondelles, épaisseur 200": etat(corniere(nom="Traversant", type_ancrage="traversant", rondelles=2, profondeur=200)),
    "entraxe saisi 80": etat(corniere(nom="Entraxe 80", entraxe=80)),
    "ELS + ELU dans une note": etat(corniere(nom="Mixte ELS"), corniere(nom="Mixte ELU", etat_limite="ELU", R=60, mode="equilibre")),
    # (audit du 28/11/2026, COR-E07 — le harnais suit : le moteur a une formule de plus, M_sous_pivot_A = R·(X′ − e/2) sous le
    #  pivot quand y_c > e ; « chaque gabarit sert au moins une fois » demande un état qui l'imprime)
    "A équilibre, pivot haut y_c = 40 (S3 sous le pivot)": etat(corniere(nom="Pivot haut", mode="equilibre", yc=40)),
    # (NA5 4/4, relecture : 3 et ◉ dans une combinaison, 4 dans une autre — deux tableaux sur l'aile verticale, pas trois)
    "A équilibre, pivot y_c = 20, Δy = 5, u_V = 10 (deux combinaisons sur l'aile verticale)": etat(corniere(
        nom="Pivot 20", profil="L 200x200x20", mode="equilibre", R=90, X=75, dx=5, Y=60, dy=5, a=120, n=4, d=20, yc=20, uV=10,
        aile_horizontale="B")),
}
NOM = "Façade « Est » & l'atelier \"Nord\""
CHANTIER = "Résidence d'Été & Cie — « Lot 2 »"
INFOS = {"nom": NOM, "chantier": CHANTIER, "indice": "C", "date": "03/04/2026"}
INTERDITS = ("indice 0", "indice A", "INDICE 0", "INDICE A")
TETE = "Note de calcul · 03/04/2026 · indice C"
# la référence de f_y de la note (option a de l'ANB) ; le tableau 3.1 de l'EN, sous ses deux écritures (« Tab. 3.1 »,
# « tableau 3.1 »), ne doit plus y paraître (3.10, 3.11, 3.12 ANB ne sont pas visés)
REF_FY = "NBN EN 1993-1-1 ANB:2018 3.2.1(1), tableaux 3.3 ANB et 3.4 ANB (fy selon l'épaisseur)"
TABLEAU_3_1 = re.compile(r"Tab(?:\.|leau)\s*3\.1(?!\d)", re.I)
# les hypothèses : les INDISPENSABLES (réponse du propriétaire du 13/12/2026), deux au plus, et un budget de caractères
# (sans blancs) fixé d'après la mesure sur les 18 états (14/12/2026 : 50 à 116 ; le plus grand + ≈ 15 % = 135 ; avant :
# six au plus, 366 à 429, budget 495) ; la mutation « hypothèses en prose longue » le dépasse
HYPOTHESES_MAX, SEUIL_HYPOTHESES = 2, 135


def norm(t):
    return O.norm(t)


def plat(t):
    return re.sub(r"\s+", "", t)


def pages_brutes(octets):
    """Le texte de chaque page dans l'ordre du dessin (pdftotext -raw : une formule reste d'un tenant)."""
    return O.pages(octets, brut=True)


STATUT_HV = "hors verdict"


def statut(ligne):
    """Le statut qui finit une ligne de titre ou du récapitulatif (« NON OK » lu avant « OK »)."""
    return next((x for x in (STATUT_HV, "NON OK", "OK") if ligne.endswith(" " + x)), None)


def nombre(x):
    """Un nombre tel que les lignes de la note l'impriment (quatre chiffres significatifs)."""
    return D.fmt(x)


def ecarts_parite(e, octets, rendus):
    """Les écarts entre la note et le moteur de l'écran, cornière par cornière (voir l'en-tête). ``rendus`` : ce que le
    générateur dit avoir imprimé (``note_a3.derniers_rendus`` : la première page et les pages de calcul de chaque note)."""
    tx = pages_brutes(octets)
    out = []
    n_recap = RC.pages(len(e["cornieres"]))             # (13/12/2026) le récapitulatif, à plusieurs cornières
    attendu_pages = 1 + n_recap
    if len(rendus) != len(e["cornieres"]):
        return [f"{len(rendus)} notes pour {len(e['cornieres'])} cornières"]
    for c, r in zip(e["cornieres"], rendus):
        res = MO.verifier(c)
        nom = res["corniere"]["nom"]
        mat, g, anc, ef = res["materiau"], res["geometrie"], res["ancrages"], res["efforts"]
        etat_l = mat["etat_limite"]
        i, k = r.debut - 1, r.note.pages
        attendu_pages += k + 1
        if i + k >= len(tx):
            out.append(f"« {nom} » : ses pages manquent")
            continue
        p1, calc, plan = norm(tx[i]), norm(" ".join(tx[i:i + k])), norm(tx[i + k])
        s1, sc = plat(p1), plat(calc)
        if f"{TX.TITRE} — {nom}" not in p1:
            out.append(f"« {nom} » p. 1 : le titre « {TX.TITRE} — {nom} » manque")
        # le bandeau, SUR SA LIGNE : statut, η max (la règle de l'écran), dimensionnante et combinaison ; la pose, le mode,
        # l'état limite (relecture adverse du 10/11/2026 : un « η max » faux se cachait derrière celui du récapitulatif)
        gv = res["gouvernant"]
        v_gov = next(v for v in res["verifications"] if v["cle"] == gv["cle"])
        bandeau = (f"{TX.STATUTS[res['statut']][0]}η max {pct_vu(res['taux_max'], v_gov['ok'])}— dimensionnant : {gv['nom']} · "
                   f"{gv['combinaison']['libelle']}Configuration {res['configuration']} · {E.LIBELLES_MODE[res['mode']]} · {etat_l}")
        if plat(bandeau) not in s1:
            out.append(f"« {nom} » p. 1 : bandeau « {bandeau} » absent")
        # les données du bandeau : la cornière, l'ancrage, la charge
        c_ = res["corniere"]
        jx = f" ± {f0(c_['dx'])}" if c_["dx"] > 0 else ""
        jy = f" ± {f0(c_['dy'])}" if c_["dy"] > 0 else ""
        donnees = [f"Cornière {res['section']['designation']} {mat['nuance']}", f"e = {f0(g['e'])} · r = {f0(g['r'])} mm",
                   f"R = {F(ef['R'], 2)} kN ({etat_l})", f"L = {f0(g['L'])} mm", f"X = {f0(c_['X'])}{jx} mm",
                   f"Y = {f0(c_['Y'])}{jy} mm",
                   f"{anc['n']} × {E.LIBELLES_TYPE_ANCRAGE[g['type_ancrage']]} Ø{f0(anc['d'])} (trou d0 = {f0(anc['d0'])} mm)",
                   f"s = {f0(anc['entraxe'])} mm ({'L/n' if g['entraxe_auto'] else 'saisi'}) · e1 = {f0(anc['distance_bout'])} mm",
                   f"a = {f0(g['a'])} mm" if g["a"] is not None else "a = L",
                   f"épaisseur traversée {f0(g['profondeur'])} mm" if g["type_ancrage"] == "traversant" else f"hef = {f0(g['profondeur'])} mm"]
        rd = g["rondelle"]
        donnees += {0: ["sans rondelle"], 1: [f"une rondelle ISO 7089 (Ø{f0(rd['normale'][0])} × {f0(rd['normale'][1])})"],
                    2: [f"rondelle large ISO 7093-1 contre l'aile (Ø{f0(rd['large'][0])} × {f0(rd['large'][1])})",
                        f"ISO 7089 sous l'écrou (Ø{f0(rd['normale'][0])} × {f0(rd['normale'][1])})"]}[g["rondelles"]]
        donnees.append(f"poutre en béton : {f0(g['support_haut'])} mm au-dessus, {f0(g['support_bas'])} mm au-dessous"
                       if g["support"] == E.POUTRE else "voile en béton")
        for x in donnees:
            if plat(x) not in s1:
                out.append(f"« {nom} » p. 1 : donnée du bandeau « {x} » absente")
        # chaque vérification : son titre (les mots de l'écran) et son taux, une décimale ; les moments M1 à M4
        for v in res["verifications"]:
            if plat(TX.titre(v)) not in sc:
                out.append(f"« {nom} » : titre « {TX.titre(v)} » absent")
            if not O.present(pct_vu(v["taux"], v["ok"]), calc):
                out.append(f"« {nom} » : taux {v['cle']} {pct_vu(v['taux'], v['ok'])} absent")
            if v["cle"] in ("S1", "S2", "S3", "S4") and not O.present(nombre(abs(v["M"])), calc):
                out.append(f"« {nom} » : M de {v['cle']} = {nombre(abs(v['M']))} absent")
        # le STATUT de chaque vérification, à SA LIGNE DU TABLEAU de son aile et au récapitulatif (NA5 : les sections en
        # deux tableaux) : OK / NON OK, ou « hors verdict » pour un maximum du congé de la méthode historique (l'écran :
        # pas de pastille) — jamais un NON OK sur une information ; la ligne du tableau est lue dans le PDF, entière
        lignes_calc = [re.sub(r"\s+", " ", x).strip() for x in "\n".join(tx[i:i + k]).splitlines()]
        rangs = [rg for _cle, tab in r.note.tableaux_imprimes for rg in tab.rangees]
        coupes = [ln for a in DS.ailes(DV.resultat(res)) for ln in a.lignes]
        # (NA5 4/4 : une coupe va au tableau de sa signature, quel que soit son ordre — 3, ◉ | 4 — : l'ordre de l'écran
        #  vaut tableau par tableau, chaque vérification une fois)
        if sorted(ln.cle for ln in coupes) != sorted(v["cle"] for v in res["verifications"]) or len(rangs) != len(coupes):
            out.append(f"« {nom} » : {len(rangs)} lignes de tableau pour {len(coupes)} vérifications")
        for rg, ln in zip(rangs, coupes):
            v = ln.v
            attendu = STATUT_HV if not v["verdict"] else ("OK" if v["ok"] else "NON OK")
            ligne_t = " ".join([rg.etiquette] + list(rg.cellules) + ([rg.taux] if rg.taux else [])
                               + [ST.verdict(rg.ok, rg.verdict, rg.mot)])
            # (étape 5, E3b, S3 point 10 — le harnais SUIT : une cellule groupe ses milliers à l'espace fine, « 1 250 » ;
            #  la ligne attendue se lit comme les lignes du PDF, toute espace pour une)
            ligne_t = re.sub(r"\s+", " ", ligne_t)
            debut_ = re.compile(rf"^\d+ {re.escape(TX.titre(v))}( |$)")
            vus = [statut(x) for x in lignes_calc if x == ligne_t] + [statut(x) for x in lignes_calc if debut_.match(x)]
            if vus != [attendu, attendu]:
                out.append(f"« {nom} » : statut de « {TX.titre(v)} » {vus} au lieu de « {attendu} » à sa ligne du tableau et "
                           "au récapitulatif")
        # H, N et V par ancrage : ELS et ELU à l'ELS ; à l'ELU les seules NELU et VELU, et rien qui dise « ELS »
        for lab, val in (("H", ef["H"]), ("NELS", anc["N_ELS"]), ("VELS", anc["V_ELS"]), ("NELU", anc["N_ELU"]), ("VELU", anc["V_ELU"])):
            if val is not None and not O.present(nombre(val), calc):
                out.append(f"« {nom} » : {lab} = {nombre(val)} absent")
        if etat_l == E.ELU:
            for mot in ("NELS", "VELS", "RELU", "σadm", "contraintes admissibles"):
                if plat(mot) in sc:
                    out.append(f"« {nom} » (ELU) : « {mot} » imprimé — rien n'est inventé pour l'ELS")
        elif not all(plat(x) in sc for x in ("NELS = ", "NELU = ", "RELU")):
            out.append(f"« {nom} » (ELS) : les efforts ELS puis ELU des ancrages manquent")
        # les résultats des formules du moteur (hors les taux partiels, bornés par η, et les lignes de la chaîne d'un
        # maximum du congé de la méthode historique que son tableau écrit par des copies nommées : DS.REECRITES) et les
        # limites
        # (NA5 4/4, relecture : une ligne de la chaîne qu'aucune case de la coupe ne lit n'est pas imprimée — B : Y′, ya,
        #  bras et H quand N = −R et V = 0 ; le contrôle « chaque ligne de chaîne imprimée est lue » est au § 5 bis)
        non_lues = {ln.cle: {k_ for k_, _s in ln.chaine} - {k_ for k_, _s in ln.lue} for ln in coupes}
        for b, subs in FO.toutes(res):
            if b["cle"] == "materiau":
                continue
            reecrites = DS.reecrites(res, b["cle"])
            for f_, s in zip(b["formules"], subs):
                if s.nd == -1 or f_["cle"] in reecrites or f_["cle"] in non_lues.get(b["cle"], ()):
                    continue
                if not O.present(nombre(s.res), calc):
                    out.append(f"« {nom} » : résultat « {FO.rendre(s)} » absent")
        for L in DV.limites(DV.resultat(res)):
            g_, m_, r_ = D.colonnes(L.sub)
            if plat(g_ + " " + m_) not in sc or plat(r_[2:].split(" ")[0]) not in sc:
                out.append(f"« {nom} » : limite « {g_} {m_} {r_} » absente")
        # chaque avertissement du moteur est nommé dans la conclusion, en entier
        for a in res["avertissements"]:
            if plat(TX.texte(a["message"])) not in sc:
                out.append(f"« {nom} » : avertissement « {a['message'][:50]} » absent de la conclusion")
        # les hypothèses : courtes
        hyp = TX.hypotheses(res)
        n_hyp = len(plat(" ".join(hyp)))
        if len(hyp) > HYPOTHESES_MAX or n_hyp > SEUIL_HYPOTHESES:
            out.append(f"« {nom} » : hypothèses trop longues ({len(hyp)} lignes, {n_hyp} caractères ; {HYPOTHESES_MAX} et "
                       f"{SEUIL_HYPOTHESES} au plus)")
        for h in hyp:
            if plat(h) not in sc:
                out.append(f"« {nom} » : hypothèse « {h[:40]} » absente")
        # la référence de f_y : l'ANB, jamais le tableau 3.1 de l'EN
        if TABLEAU_3_1.search(calc):
            out.append(f"« {nom} » : la note cite le tableau 3.1 de l'EN 1993-1-1 (« {TABLEAU_3_1.search(calc).group(0)} »)")
        if plat(REF_FY) not in sc:
            out.append(f"« {nom} » : la référence de fy « {REF_FY} » manque")
        # les dessins de la colonne grise : leurs cotes et la charge
        for x in (f"R = {F(ef['R'], 2).replace(',00', '')} kN", f"L = {f0(g['L'])}"):
            if x not in calc:
                out.append(f"« {nom} » : le texte du dessin « {x} » manque")
        # le plan de principe, sur sa page : son titre, son échelle, son cartouche
        if not ("PLAN DE PRINCIPE" in plan and f"Échelle 1:" in plan and res["section"]["designation"] in plan
                and nom in plan):
            out.append(f"« {nom} » : la page du plan de principe (titre, échelle, cartouche) manque")
    if len(tx) != attendu_pages:
        out.append(f"{len(tx)} pages pour {attendu_pages} attendues (garde, récapitulatif à plusieurs cornières, calcul et "
                   "plan de chaque cornière)")
    # le sommaire de la garde : le récapitulatif (à plusieurs cornières, page 2), la ligne de chaque cornière (son nom, sa
    # désignation) et sa page
    annonces = [int(x) for x in re.findall(r"page (\d+)", tx[0])]
    if annonces != [2] * bool(n_recap) + [r.debut for r in rendus] or ("Récapitulatif des cornières" in tx[0]) != bool(n_recap):
        out.append(f"sommaire : pages annoncées {annonces}, pages réelles {[r.debut for r in rendus]}")
    for c, r in zip(e["cornieres"], rendus):
        res = MO.verifier(c)
        if plat(f"{res['corniere']['nom']} — {res['section']['designation']}") not in plat(tx[0]):
            out.append(f"sommaire : la ligne de « {res['corniere']['nom']} » manque")
        # (13/12/2026) le récapitulatif : chaque cornière, son profil, son verdict, son taux (avec les taux) et sa dimensionnante
        if n_recap:
            rp = plat(tx[1])
            gv = res["gouvernant"]
            v_gov = next(v for v in res["verifications"] if v["cle"] == gv["cle"])
            attendus = [res["corniere"]["nom"], f"{res['section']['designation']} {res['materiau']['nuance']}",
                        TX.STATUTS[res["statut"]][0], gv["nom"]] + ([pct_vu(res["taux_max"], v_gov["ok"])] if "%" in rp else [])
            out += [f"récapitulatif : « {x} » de « {res['corniere']['nom']} » manque" for x in attendus if plat(x) not in rp]
    return out


def ecarts_identification(octets, infos=INFOS):
    tx = pages_brutes(octets)
    out = []
    tout = norm(" ".join(tx))
    out += [f"« {x} » imprimé" for x in INTERDITS if x in tout]
    g = plat(tx[0])
    for lab, val in (("PROJET", infos["chantier"]), ("PARTIE", infos["nom"]), ("DATE", infos["date"]), ("INDICE", infos["indice"])):
        if plat(lab + val) not in g:
            out.append(f"garde : {lab} {val} absent")
    for i, t in enumerate(tx[1:]):
        n = norm(t)
        if "Récapitulatif des cornières" in n and f"indice {infos['indice']}" not in n:
            continue                                   # (le récapitulatif d'un document de plusieurs cornières : sans en-tête)
        if "PLAN DE PRINCIPE" in n:
            if not (infos["date"] in n and f"indice {infos['indice']}" in n):
                out.append(f"page {i + 2} (plan) : la date et l'indice manquent au cartouche")
        elif f"{infos['date']} · indice {infos['indice']}" not in n:
            out.append(f"page {i + 2} : « {infos['date']} · indice {infos['indice']} » absent de l'en-tête")
    return out


def formats(octets):
    """Les dimensions (pt) de chaque page, lues dans le PDF."""
    return [(float(a), float(b)) for a, b in re.findall(rb"/MediaBox \[\s*0 0 ([\d.]+) ([\d.]+)\s*\]", octets)]


def note(e, infos=INFOS):
    """(octets, rendus) : la note du site (``note_corniere.fichier``) et ce que le générateur a imprimé."""
    f = NC.fichier(copy.deepcopy(e), infos)
    return base64.b64decode(f["base64"]), list(NT.derniers_rendus), f


# ---------------------------------------------------------------- 1. la note de chaque état, la parité
NOTES, DUREES, PAGES = {}, {}, {}
for nom_e, e in ETATS.items():
    t0 = time.time()
    octets, rendus, f = note(e)
    DUREES[nom_e] = time.time() - t0
    NOTES[nom_e] = (octets, rendus)
    tx = pages_brutes(octets)
    PAGES[nom_e] = [r.note.pages for r in rendus]
    chk(f"{nom_e} : un PDF A3 paysage ({len(tx)} pages, {len(octets) // 1000} ko, {DUREES[nom_e]:.2f} s), nommé d'après la note, "
        "rien qui déborde", octets[:5] == b"%PDF-" and f["nom"] == f"Note de calcul - {C.nom_fichier(NOM, '')}.pdf"
        and f["type"] == "application/pdf" and not NT.derniers_avertissements and C.refus_fichier(f) is None
        and all(abs(w - 1190.55) < 1 and abs(h - 841.89) < 1 for w, h in formats(octets)),
        (octets[:8], len(tx), f["nom"], NT.derniers_avertissements, formats(octets)[:2]))
    ec = ecarts_parite(e, octets, rendus)
    chk(f"{nom_e} : parité avec le moteur — bandeau et données, titres et taux, M1 à M4, H, N et V, formules, limites, "
        "avertissements, hypothèses courtes, référence de fy, plan de principe", not ec, ec[:5])
    ec = ecarts_identification(octets)
    chk(f"{nom_e} : l'identification de la note du site dans la garde et l'en-tête de chaque page", not ec, ec[:4])
chk("au moins seize états, dont deux notes à deux cornières et une note qui mêle ELS et ELU",
    len(ETATS) >= 16 and sum(1 for e in ETATS.values() if len(e["cornieres"]) == 2) >= 2
    and any({c.get("etat_limite", "ELS") for c in e["cornieres"]} == {"ELS", "ELU"} for e in ETATS.values()))
print(f"--   durée de génération : {min(DUREES.values()):.2f} à {max(DUREES.values()):.2f} s par note (CPython, {len(ETATS)} notes)")
print("--   pages de calcul : " + " ; ".join(f"{n} {p}" for n, p in PAGES.items()))
n_hyp = [len(plat(" ".join(TX.hypotheses(MO.verifier(c))))) for e in ETATS.values() for c in e["cornieres"]]
print(f"--   hypothèses (caractères sans blancs) : {min(n_hyp)} à {max(n_hyp)} (budget {SEUIL_HYPOTHESES})")
chk("une page de calcul pour chaque cornière des 18 états (deux au plus : la règle du 12/12/2026)",
    all(p == 1 for ps in PAGES.values() for p in ps), PAGES)

# la note v1 relue : l'avis de relecture est nommé (attention), le nom et la saisie libre gardés
tv1 = norm(" ".join(pages_brutes(NOTES["note v1 relue (modèle lame), saisie libre"][0])))
chk("une note v1 relue : l'avis « modèle lame » est dans la conclusion, le nom et la saisie libre 100 × 100 × 10 gardés",
    "modèle lame" in tv1 and "Ancienne" in tv1 and "100 × 100 × 10" in tv1 and "saisie libre" in tv1, tv1[:300])
# la garde (ancrage bas) : l'avertissement rouge avec ses deux pourcentages ; la conclusion « à vérifier »
res_g = MO.verifier(ETATS["garde : ancrage bas, cas de contrôle, R_ELU saisie"]["cornieres"][0])
tg = norm(" ".join(pages_brutes(NOTES["garde : ancrage bas, cas de contrôle, R_ELU saisie"][0])))
chk("la garde : l'avertissement rouge « équilibre P1 plus sévère » avec ses deux pourcentages est dans la conclusion ; "
    "RELU saisie (68,9 kN), pas « 1,5·R »",
    res_g["garde"]["depasse"] and f"{100 * res_g['garde']['taux_equilibre_P1']:.1f} %".replace(".", ",") in tg
    and f"{100 * res_g['garde']['taux_historique']:.1f} %".replace(".", ",") in tg and "plus sévère" in tg and "68,9" in tg
    and "RELU = 1,5·R" not in tg, [x for x in tg.split(". ") if "sévère" in x or "68,9" in x][:3])
# la configuration B : la section nette, la pression sur le support, le mode imposé
tb = norm(" ".join(pages_brutes(NOTES["B, Y = 85"][0])))
res_b = MO.verifier(ETATS["B, Y = 85"]["cornieres"][0])
chk("la configuration B : la section nette (bnet, la face du trou), la pression sur le support, l'avertissement du mode imposé",
    "Section nette · aile verticale" in tb and "face dessus du trou" in tb and "bnet = L − n·d0" in tb
    and D.fmt(res_b["ancrages"]["pression_support"]) in tb and "Pression du bout libre sur le support" in tb
    and "formules du classeur ne s'appliquent pas" in tb, [x for x in tb.split(" · ") if "nette" in x][:3])
# l'ELU : la conclusion dit le critère ; les limites fy/γM0 et fy/(√3·γM0) ; la dernière ligne écrit la limite fy/γM0
te = norm(" ".join(pages_brutes(NOTES["ELU, R = 60 saisie à l'ELU (A historique)"][0])))
chk("l'ELU : la conclusion dit « à l'ELU (critère de von Mises, EN 1993-1-1 § 6.2.1(5)) » ; les limites « fy/γM0 = 355/1,00 » "
    "et « fy/(√3·γM0) = 355/(√3 × 1,00) » ; la dernière ligne « η = σéq/(fy/γM0) »",
    "CORNIÈRE CONFORME à l'ELU (critère de von Mises, EN 1993-1-1 § 6.2.1(5))" in te and "fy/γM0 = 355/1,00" in te
    and "fy/(√3·γM0) = 355/(√3 × 1,00)" in te and "η = σéq/(fy/γM0)" in te and "RELU" not in te,
    [x for x in te.split(" · ") if "ELU" in x][:4])
# la note ELS + ELU : chaque cornière dit son état limite, sa limite
tm = pages_brutes(NOTES["ELS + ELU dans une note"][0])
r_m = NOTES["ELS + ELU dans une note"][1]
chk("une note ELS + ELU : la cornière ELS écrit « σadm = fy/coef », celle de l'ELU « fy/γM0 = 355/1,00 », chacune son état limite "
    "au bandeau", "σadm = fy/coef = 355/1,50" in norm(tm[r_m[0].debut - 1]) and "fy/γM0 = 355/1,00" in norm(tm[r_m[1].debut - 1])
    and "· ELS" in norm(tm[r_m[0].debut - 1]) and "· ELU" in norm(tm[r_m[1].debut - 1]), [norm(tm[r.debut - 1])[:200] for r in r_m])
# les mots de l'écran : les titres des vérifications (copie nommée, liée ici)
chk("les titres des vérifications sont les mots de l'écran : note_a3_textes.COURTS et AILES = api_web/corniere.COURTS et AILES "
    "(copie nommée)", TX.COURTS == COR.COURTS and TX.AILES == COR.AILES, (TX.COURTS, COR.COURTS))

# ---------------------------------------------------------------- 2. chaque formule ré-évaluée
n_sub, ecarts = 0, []
for nom_e, e in ETATS.items():
    for c in e["cornieres"]:
        res = MO.verifier(c)
        for b, subs in FO.toutes(res):
            for s in subs:
                n_sub += 1
                ok1, v1 = FO.verifier(s)
                ok2, v2 = FO.exact(s)
                if not (ok1 and ok2):
                    ecarts.append((nom_e, b["cle"], FO.rendre(s), v1, v2))
chk(f"{n_sub} formules (tous les blocs de {sum(len(e['cornieres']) for e in ETATS.values())} cornières) ré-évaluées : les nombres imprimés redonnent le "
    "résultat du moteur (arrondi d'affichage) et les termes exacts le redonnent à 1e-9", not ecarts and n_sub >= 1200, ecarts[:4])
cles_moteur = {f["cle"] for e in ETATS.values() for c in e["cornieres"] for b in MO.verifier(c)["calcul"] for f in b["formules"]}
chk("chaque clé de formule que le moteur nomme a son gabarit, et chaque gabarit sert au moins une fois (dont les quatre de l'ELU)",
    cles_moteur <= set(FO.GABARITS) and set(FO.GABARITS) <= cles_moteur
    and {"sigma_lim_ELU", "tau_lim_ELU", "N_ELU_direct", "V_ELU_direct"} <= cles_moteur,
    (sorted(cles_moteur - set(FO.GABARITS)), sorted(set(FO.GABARITS) - cles_moteur)))
# ---------------------------------------------------------------- 3. l'identification, le nom du fichier, la correspondance
e2 = ETATS["deux cornières (A avec a = 100, B avec u_V = 0 et c = 10)"]
chk("infos_doc : la correspondance de la poutre (projet = chantier, partie = nom, indice, date)",
    NC.infos_doc(e2, INFOS) == {"nom_projet": CHANTIER, "partie": NOM, "indice": "C", "date": "03/04/2026"})
chk("sans chantier : projet = le nom de la note, partie = « Cornières d'appui » ; sans infos : le nom de la cornière seule, indice A",
    NC.infos_doc(e2, {"nom": "Terrasse"}) == {"nom_projet": "Terrasse", "partie": NC.TITRE, "indice": "A"}
    and NC.infos_doc(ETATS["A équilibre"], {}) == {"nom_projet": "Équilibre", "partie": NC.TITRE, "indice": "A"}
    and NC.infos_doc(e2, {}) == {"nom_projet": NC.TITRE, "partie": NC.TITRE, "indice": "A"})
f_sans = NC.fichier(copy.deepcopy(ETATS["A équilibre"]), {})
t_sans = norm(" ".join(pages_brutes(base64.b64decode(f_sans["base64"]))))
chk("sans infos : le fichier porte le nom de la cornière, la garde dit « indice A » et la date du jour",
    f_sans["nom"] == "Note de calcul - Équilibre.pdf" and "indice A" in t_sans and time.strftime("%d/%m/%Y") in t_sans, (f_sans["nom"], t_sans[:200]))
f_dang = NC.fichier(copy.deepcopy(ETATS["A équilibre"]), {"nom": "Note <b>/x"})
chk("un nom de note dangereux donne un nom de fichier sûr (celui de commun.nom_fichier)",
    f_dang["nom"] == C.nom_fichier("Note de calcul - Note <b>/x", "pdf") and "<" not in f_dang["nom"] and "/" not in f_dang["nom"]
    and C.refus_fichier(f_dang) is None, f_dang["nom"])

# ---------------------------------------------------------------- 4. les refus
try:
    NC.pdf({"version": 2, "cornieres": []}, INFOS)
    refus_vide = False
except ValueError as err:
    refus_vide = "aucune cornière" in str(err)
chk("une note sans cornière est refusée avec un message", refus_vide)
try:
    NC.pdf(etat(corniere(nom="Hors", X=10)), INFOS)
    refus_hors = None
except ValueError as err:
    refus_hors = str(err)
chk("une cornière hors domaine (la charge dans l'angle) est refusée avec le message du moteur et son nom",
    refus_hors is not None and "« Hors »" in refus_hors, refus_hors)
vrai_construire = NT.NoteA3.construire


def construire_debordant(self, d):
    w = vrai_construire(self, d)
    self.warnings.append("cadre 2, page 1 : 12 pt")
    return self.warnings


NT.NoteA3.construire = construire_debordant
try:
    NC.pdf(copy.deepcopy(ETATS["A historique (cornière neuve)"]), INFOS)
    refus_deb = None
except ValueError as err:
    refus_deb = str(err)
finally:
    NT.NoteA3.construire = vrai_construire
chk("une note qui déborde de sa mise en page est refusée (« ne sort pas tronquée »), jamais imprimée à moitié",
    refus_deb is not None and "tronquée" in refus_deb, refus_deb)

# ---------------------------------------------------------------- 5. les mutations
e_mut = ETATS["deux cornières (A avec a = 100, B avec u_V = 0 et c = 10)"]
e_a = ETATS["A historique (cornière neuve)"]


def mute(e, attr_obj, nom_attr, valeur):
    """La note de ``e`` avec ``attr_obj.nom_attr`` remplacé par ``valeur`` le temps de la faire : (octets, rendus)."""
    vrai = getattr(attr_obj, nom_attr)
    setattr(attr_obj, nom_attr, valeur)
    try:
        return note(e)[:2]
    finally:
        setattr(attr_obj, nom_attr, vrai)


vrai_page = TX.page
deja = []


def page_oublieuse(res, doc_meta):
    """La deuxième cornière imprimée à la place de... la première : une cornière oubliée."""
    deja.append(res)
    return vrai_page(deja[0], doc_meta)


o, r = mute(e_mut, NT.TX, "page", page_oublieuse)
chk("mutation « une cornière oubliée » (la première imprimée deux fois) : la parité rougit", ecarts_parite(e_mut, o, r) != [])
vrai_verifier = MO.verifier
o, r = mute(e_a, NT.MO, "verifier", lambda c: vrai_verifier(dict(MO.normaliser(c), dy=0.0)))
chk("mutation « une donnée non transmise au moteur » (la tolérance dy oubliée) : la parité rougit", ecarts_parite(e_a, o, r) != [])
E_mute = types.SimpleNamespace(**{k: v for k, v in vars(E).items() if not k.startswith("__")})
E_mute.LIBELLES_MODE = {E.HISTORIQUE: "méthode du classeur", E.EQUILIBRE: "équilibre"}
o, r = mute(e_a, TX, "E", E_mute)
chk("mutation « le mode mal nommé » : la parité rougit", ecarts_parite(e_a, o, r) != [])

res0 = MO.verifier(e_a["cornieres"][0])
vrai_gab = FO.GABARITS["Xe"]
FO.GABARITS["Xe"] = (("X", "r", "e"), "X - r", 1)
try:
    s_mut = next(s for s in FO.chaine(FO.bloc(res0, "S1")) if s.nom == "Xe")
    rouge = not FO.exact(s_mut)[0] and not FO.verifier(s_mut)[0]
finally:
    FO.GABARITS["Xe"] = vrai_gab
chk("mutation « un gabarit faux » (Xe = X − r) : la ré-évaluation rougit", rouge)

vrai_infos = NC.infos_doc
NC.infos_doc = lambda etat_, infos: {k: v for k, v in vrai_infos(etat_, infos).items() if k != "indice"}
try:
    o, _r = note(e_a)[:2]
finally:
    NC.infos_doc = vrai_infos
chk("mutation « l'indice de la note perdu » : l'identification rougit (« indice 0 » imprimé)", ecarts_identification(o) != [])

vrai_bandeau = TX.bandeau


def bandeau_faux(res, doc, sans):
    """Le bandeau imprime l'η de la PREMIÈRE vérification (S1) à la place de l'η max ; le récapitulatif, lui, reste
    juste — la parité doit le voir sur la ligne du bandeau, pas « quelque part dans la page »."""
    faux = dict(res, taux_max=res["verifications"][0]["taux"])
    return vrai_bandeau(faux, doc, sans)


o, r = mute(e_a, TX, "bandeau", bandeau_faux)
ec = ecarts_parite(e_a, o, r)
chk("mutation « l'η max du bandeau pris sur S1 » (le récapitulatif écrit un « Taux maximal » juste) : la parité rougit, sur la "
    "ligne du bandeau", ec != [] and all("bandeau" in x for x in ec), ec[:3])

vrai_conc = TX.conclusion
o, r = mute(e_a, TX, "conclusion", lambda res, sans: vrai_conc(dict(res, avertissements=res["avertissements"][1:]), sans))
ec = ecarts_parite(e_a, o, r)
chk("mutation « un avertissement du moteur tu » (le premier retiré de la conclusion) : la parité rougit sur cet avertissement",
    ec and all("avertissement" in x for x in ec), ec[:3])

vrai_tableau = SE.tableau


def tableau_juge(g, gouvernant, sans):
    """(NA5) Le tableau d'une aile dont chaque ligne est jugée : « hors verdict » perdu, OK / NON OK à sa place."""
    t_ = vrai_tableau(g, gouvernant, sans)
    for rg in t_.rangees:
        rg.verdict = True
    return t_


o, r = mute(e_a, SE, "tableau", tableau_juge)
ec = ecarts_parite(e_a, o, r)
chk("mutation « le maximum du congé jugé » (historique : « hors verdict » perdu dans le tableau, OK / NON OK à sa place) : la "
    "parité rougit sur le statut des deux maxima", len(ec) == 2 and all("statut" in x for x in ec), ec[:3])

PROSE = ["A — aile horizontale EN BAS : la charge pose sur l'aile horizontale, l'aile verticale monte le long du mur, l'ancrage est "
         "au-dessus de l'angle ; le talon s'appuie sur le mur, l'aile verticale est tendue",
         "Méthode aux contraintes admissibles, efforts ELS non majorés : σadm = fy/1,5 = 236,7 N/mm² · τadm = σadm/√3 = 136,6 N/mm²"]
vrai_hyp = TX.hypotheses
o, r = mute(e_a, TX, "hypotheses", lambda res: vrai_hyp(res) + PROSE)
TX.hypotheses = lambda res: vrai_hyp(res) + PROSE
try:
    ec = ecarts_parite(e_a, o, r)
finally:
    TX.hypotheses = vrai_hyp
chk("mutation « les hypothèses en prose longue » (les phrases d'avant ajoutées) : la parité rougit sur leur longueur",
    ec and all("hypothèses trop longues" in x for x in ec), ec[:3])

vrai_donnees = TX.donnees
e_tr = ETATS["boulon traversant, deux rondelles, épaisseur 200"]
o, r = mute(e_tr, TX, "donnees", lambda res: [re.sub(r" · rondelle large[^|]*", "", x) for x in vrai_donnees(res)])
ec = ecarts_parite(e_tr, o, r)
chk("mutation « les rondelles non imprimées » : la parité rougit sur les deux rondelles (ISO 7093-1 contre l'aile, ISO 7089 "
    "sous l'écrou)", len(ec) == 2 and all("ISO 70" in x for x in ec), ec[:3])

o, r = mute(e_a, TX, "REFERENCES", TX.REFERENCES.replace("NBN EN 1993-1-1 ANB:2018 3.2.1(1), tableaux 3.3 ANB et 3.4 ANB "
                                                          "(fy selon l'épaisseur)", "EN 1993-1-1 Tab. 3.1 (fy)"))
ec = ecarts_parite(e_a, o, r)
chk("mutation « la référence de fy remise sur le tableau 3.1 de l'EN (Tab. 3.1, option b) » : la parité rougit — « Tab. 3.1 » "
    "présent, la référence de l'ANB absente", len(ec) == 2 and any("tableau 3.1" in x for x in ec) and any("ANB:2018" in x for x in ec),
    ec[:3])

o, r = mute(e_a, NT.PL.Plan, "construire", lambda self, d: (d.t(40, 800, "page sans plan", "Carlito", 8, "#000000"), [])[1])
ec = ecarts_parite(e_a, o, r)
chk("mutation « le plan de principe absent » (sa page sans le plan) : la parité rougit sur la page du plan",
    ec and all("plan de principe" in x for x in ec), ec[:3])

# ---------------------------------------------------------------- 5 bis. NA5 : les sections en deux tableaux, la carte
# Demande du propriétaire du 13/12/2026 : les quatre sections (et les maxima du congé) en DEUX tableaux, l'aile
# horizontale et l'aile verticale, une ligne par coupe ; la carte de von Mises de l'écran intégrée, ses nombres ceux des
# tableaux, avec sa ligne de vérité (« pas un calcul par éléments finis »). Chaque contrôle a sa version cassée exprès.
import dataclasses  # noqa: E402
from acier.corniere import note_a3_plan as PL  # noqa: E402
from acier.corniere import note_a3_carte as CA  # noqa: E402
from acier.note_a3.page import TableauCalcul  # noqa: E402
from acier.corniere import schemas as SC  # noqa: E402


AILES = DS.ailes        # (la référence des contrôles : les tableaux que le côté moteur écrit, avant toute mutation)


def fautes_na5(e, octets, rendus, sans=False):
    """Les fautes NA5 d'une note : (deux tableaux, une ligne par coupe, cases du moteur, carte, ligne de vérité)."""
    f = {k: [] for k in ("tableaux", "lignes", "cases", "carte", "verite", "chaine")}
    tx = pages_brutes(octets)
    for c, r in zip(e["cornieres"], rendus):
        res = MO.verifier(c)
        R_ = DV.resultat(res)
        ailes = AILES(R_)
        nom = res["corniere"]["nom"]
        calc = norm(" ".join(tx[r.debut - 1:r.debut - 1 + r.note.pages]))
        lignes_calc = [re.sub(r"\s+", " ", x).strip() for x in "\n".join(tx[r.debut - 1:r.debut - 1 + r.note.pages]).splitlines()]
        # deux chapitres, « Aile horizontale » et « Aile verticale », chacun ses tableaux ; plus aucun chapitre par section
        cles = [k for k, _t in r.note.tableaux_imprimes]
        if sorted(set(cles)) != ["aile_h", "aile_v"] or len(cles) != sum(len(a.groupes) for a in ailes):
            f["tableaux"].append(f"« {nom} » : tableaux {cles}")
        for titre_ in ("Aile horizontale", "Aile verticale"):
            if not any(re.match(rf"^\d+ {titre_}( |$)", x) for x in lignes_calc):
                f["tableaux"].append(f"« {nom} » : chapitre « {titre_} » absent")
        for v in res["verifications"]:
            n_ = sum(1 for x in lignes_calc if re.match(rf"^\d+ {re.escape(TX.titre(v))}( |$)", x))
            if n_ != 1:
                f["tableaux"].append(f"« {nom} » : « {TX.titre(v)} » {n_} fois en tête de ligne (le récapitulatif seul)")
        # une ligne par coupe : 1, 2, ◉ ; 3, 4, ◉ (et la section nette) — dans l'ordre de l'écran, tableau par tableau
        par_aile = {}
        for k, tab in r.note.tableaux_imprimes:
            par_aile.setdefault(k, []).extend(rg.etiquette for rg in tab.rangees)
        attendu_ = {a.cle: [DS.ETIQUETTES[ln.cle] for ln in a.lignes] for a in ailes}
        for a in ailes:
            ver = [DS.ETIQUETTES[v["cle"]] for v in res["verifications"] if v["aile"] == a.aile]
            if par_aile.get(a.cle) != attendu_[a.cle] or sorted(par_aile.get(a.cle, [])) != sorted(ver):
                f["lignes"].append(f"« {nom} » : {a.cle} {par_aile.get(a.cle)} au lieu de {ver}")
        # (NA5 4/4) des tableaux d'une aile qui ont la même signature n'en font qu'un, quel que soit l'ordre des coupes ;
        # chaque ligne de chaîne imprimée au-dessus d'un tableau est lue par un en-tête de ce tableau ou par une ligne
        # imprimée après elle ; une donnée n'est imprimée qu'une fois par chapitre
        for a in ailes:
            sig = [g.lignes[0].signature() for g in a.groupes]
            if len(set(sig)) != len(sig):
                f["chaine"].append(f"« {nom} » : {a.cle}, deux tableaux de même signature {[[ln.cle for ln in g.lignes] for g in a.groupes]}")
        for b_ in [b_ for g_ in r.note.P.groupes for b_ in g_.blocs if b_.cle in ("aile_h", "aile_v")]:
            seg, donnees_ = [], []
            for x in b_.lignes:
                if isinstance(x, TableauCalcul):
                    lus_ = [c_.formule for c_ in x.colonnes] + [x.taux.partition(" = ")[2]]
                    for i_, y in enumerate(seg):
                        if y.pleine or y.note or not y.resultat or y.gauche.split(" = ")[0] in ("t", "t(s)", "d0", "bnet"):
                            continue
                        sym_ = y.gauche.split(" = ")[0]
                        apres_ = lus_ + [z.gauche.partition(" = ")[2] for z in seg[i_ + 1:]]
                        if not any(re.search(rf"(?<![\w′]){re.escape(sym_)}(?![\w′])", z) for z in apres_):
                            f["chaine"].append(f"« {nom} » : {b_.cle}, « {y.gauche} » imprimée, lue par aucune formule")
                    seg = []
                    continue
                seg.append(x)
                if getattr(x, "pleine", False) and " = " in x.gauche and "(§" not in x.gauche:
                    donnees_ += x.gauche.split(" · ")
            doubles = sorted({d_ for d_ in donnees_ if donnees_.count(d_) > 1})
            if doubles:
                f["chaine"].append(f"« {nom} » : {b_.cle}, données imprimées deux fois {doubles}")
        # chaque case : la grandeur du moteur, au chiffre de la note (σéq, η, W, s, t)
        rangs = [rg for _k, tab in r.note.tableaux_imprimes for rg in tab.rangees]
        cols = [[c_.symbole for c_ in tab.colonnes] for _k, tab in r.note.tableaux_imprimes for _rg in tab.rangees]
        for rg, cs_, ln in zip(rangs, cols, [ln for a in ailes for ln in a.lignes]):
            v = ln.v
            for sym, cle_ in (("σéq", "sigma_eq"), ("W", "W"), ("s", "s"), ("t", "t"), ("σ", "sigma"), ("τ", "tau")):
                if sym in cs_ and rg.cellules[cs_.index(sym)] != D.fmt(v[cle_]).replace("-", "−"):
                    f["cases"].append(f"« {nom} » : {DS.ETIQUETTES[v['cle']]} {sym} = {rg.cellules[cs_.index(sym)]} ≠ moteur {D.fmt(v[cle_])}")
            if not sans and rg.taux != pct_vu(v["taux"], v["ok"]):
                f["cases"].append(f"« {nom} » : {DS.ETIQUETTES[v['cle']]} η = {rg.taux} ≠ {pct_vu(v['taux'], v['ok'])}")
        # la carte : posée, lisible ; mêmes mailles et mêmes couleurs que la vue de l'écran ; ses nombres ceux des
        # tableaux (σéq des sections, σéq et s des maxima, le haut de la barre) ; sans les taux, aucun %
        figs = [x for x in r.note.figures_posees if x["cle"] == SE.CLE_CARTE]
        if len(figs) != 1 or figs[0]["texte"] < 6.0:
            f["carte"].append(f"« {nom} » : carte posée {len(figs)} fois, texte {[round(x['texte'], 2) for x in figs]}")
            continue
        vue_note, vue_ecran = figs[0]["dessin"], SC.contraintes(res, None, False)        # (la carte que la note a peinte)
        mailles = lambda d_: [(p_["pts"], p_["fill"]) for p_ in d_.corps if p_.get("t") == "poly" and p_.get("fill")]
        if mailles(vue_note) != mailles(vue_ecran) or not mailles(vue_note):
            f["carte"].append(f"« {nom} » : les mailles de la carte ne sont pas celles de l'écran")
        textes_ = []

        def lire(el):
            if el.get("t") == "text":
                textes_.append(el["txt"])
            for x in el.get("enfants") or []:
                lire(x)
        for el in vue_note.corps + vue_note.cotes:
            lire(el)
        par = {ln.cle: ln for a in ailes for ln in a.lignes}
        cel = lambda k, sym: SE.nombre(par[k].cellules[sym])
        attendus = [cel(k, "σéq") for k in ("S1", "S2", "S3", "S4") if k in par]
        attendus += [f"{cel(k, 'σéq')} · s = {cel(k, 's')}" for k in ("max_h", "max_v") if k in par]
        maxi_ = [par[k] for k in ("max_h", "max_v") if k in par]
        if not maxi_:
            f["carte"].append(f"« {nom} » : aucun maximum du congé dans les tableaux, la barre de la carte sans son haut")
            continue
        haut = max(maxi_, key=lambda ln: ln.v["taux"])
        attendus += [cel(haut.cle, "σéq")] + ([] if sans else [pct_vu(haut.v["taux"], haut.v["ok"])])
        manque = [x for x in attendus if x not in textes_]
        if manque:
            f["carte"].append(f"« {nom} » : sur la carte, {manque} absents (les nombres des tableaux)")
        if sans and any("%" in x for x in textes_):
            f["carte"].append(f"« {nom} » : un % sur la carte sans les taux")
        if not all(x in calc for x in attendus):
            f["carte"].append(f"« {nom} » : les nombres de la carte absents du PDF")
        # la ligne de vérité, sous la carte
        if "pas un calcul par éléments finis" not in calc or plat(SE.VERITE) not in plat(calc):
            f["verite"].append(f"« {nom} » : la ligne « pas un calcul par éléments finis » manque sous la carte")
    return f


F5 = {k: [] for k in ("tableaux", "lignes", "cases", "carte", "verite", "chaine")}
for nom_e, (octets, rendus) in NOTES.items():
    for k_, v_ in fautes_na5(ETATS[nom_e], octets, rendus).items():
        F5[k_] += [f"{nom_e} : {x}" for x in v_]
o_s, r_s = note(e_a, dict(INFOS, sans_taux=True))[:2]
for k_, v_ in fautes_na5(e_a, o_s, r_s, sans=True).items():
    F5[k_] += [f"sans taux : {x}" for x in v_]
chk(f"NA5 : DEUX tableaux, « Aile horizontale » et « Aile verticale » (un par combinaison commune) ; plus aucun chapitre par "
    f"section, chaque vérification nommée au seul récapitulatif ({len(NOTES)} états et le défaut sans taux)", not F5["tableaux"],
    F5["tableaux"][:3])
chk("NA5 : une ligne par coupe, dans l'ordre de l'écran tableau par tableau — 1, 2, ◉ ; 3, 4, ◉, section nette", not F5["lignes"], F5["lignes"][:3])
chk("NA5 : chaque case est la grandeur du moteur au chiffre de la note (s, t, W, σ, τ, σéq ; η par la règle de l'écran)",
    not F5["cases"], F5["cases"][:3])
chk("NA5 : la carte de von Mises est posée, lisible (≥ 6 pt), aux mailles et aux couleurs de l'écran, ses nombres ceux des "
    "tableaux (σéq des sections, σéq et s des maxima, le haut de la barre), sans % sans les taux", not F5["carte"], F5["carte"][:3])
chk("NA5 : la ligne de vérité sous la carte — des contraintes de poutre, « pas un calcul par éléments finis »", not F5["verite"],
    F5["verite"][:3])
chk("NA5 4/4 : une aile n'a qu'un tableau par signature (les coupes regroupées quel que soit leur ordre) ; chaque ligne de "
    "chaîne imprimée est lue par une formule ; une donnée n'est imprimée qu'une fois par chapitre", not F5["chaine"],
    F5["chaine"][:3])
NB_TABLEAUX = {nom_e: [len(a.groupes) for c_ in e_["cornieres"] for a in AILES(DV.resultat(MO.verifier(c_)))]
               for nom_e, e_ in ETATS.items() if "Ancienne" not in str(e_)}
chk("NA5 4/4 : deux tableaux par aile au plus, et un seul pour l'aile horizontale — un second tableau quand la formule d'une "
    f"grandeur, la source de N ou V ou la combinaison lue changent ({sum(max(v) > 1 for v in NB_TABLEAUX.values())} états sur "
    f"{len(NB_TABLEAUX)} en ont deux)", all(max(v) <= 2 and all(n_ == 1 for n_ in v[0::2]) for v in NB_TABLEAUX.values()),
    {k: v for k, v in NB_TABLEAUX.items() if max(v) > 2 or any(n_ != 1 for n_ in v[0::2])})
import inspect  # noqa: E402
chk("NA5 4/4 : la vue « contraintes » de l'écran n'a pas de crochet pour la note (schemas.py, l'empreinte de calcul du "
    "module, ne bouge pas quand la note change) : la note pose ses nombres sur le dessin de l'écran (note_a3_carte)",
    list(inspect.signature(SC.contraintes).parameters) == ["res", "fs", "interactif"])


def casse(objet, attr, valeur, quoi, e=None):
    """La note par défaut (ou celle de l'état ``e``) avec ``objet.attr`` remplacé par ``valeur`` : les fautes NA5 de la
    clé ``quoi``."""
    e = e or e_a
    vrai = getattr(objet, attr)
    setattr(objet, attr, valeur)
    try:
        o_, r_ = note(e)[:2]
        return fautes_na5(e, o_, r_)[quoi]
    finally:
        setattr(objet, attr, vrai)


vrai_ailes = DS.ailes


def ailes_eclatees(R_):
    """Une aile en un tableau par coupe : les chapitres d'avant, sous un autre nom."""
    out_ = vrai_ailes(R_)
    for a in out_:
        a.groupes = [DS.Groupe([ln], g.colonnes, g.donnees, g.communes, g.lieux, g.ou) for g in a.groupes for ln in g.lignes]
    return out_


def ailes_sans_maximum(R_):
    out_ = vrai_ailes(R_)
    for a in out_:
        for g in a.groupes:
            g.lignes = [ln for ln in g.lignes if ln.cle not in ("max_h", "max_v")]
    return out_


vrai_nombre = SE.nombre
chk("NA5 cassée exprès : une aile en un tableau par coupe — le contrôle des deux tableaux rougit",
    casse(DS, "ailes", ailes_eclatees, "tableaux") != [])
chk("NA5 cassée exprès : le maximum du congé retiré des tableaux — le contrôle d'une ligne par coupe rougit",
    casse(DS, "ailes", ailes_sans_maximum, "lignes") != [])
chk("NA5 cassée exprès : une case arrondie à trois chiffres (« 177,3 » → « 177 ») — le contrôle des cases du moteur rougit",
    casse(SE, "nombre", lambda s_: vrai_nombre(s_).split(",")[0] if s_.nom == "σ" else vrai_nombre(s_), "cases") != [])
chk("NA5 cassée exprès : le maximum de la carte écrit comme l'écran (« 85,2 % · s = 26,5 ») — le contrôle de la carte rougit",
    casse(SE.EtiquettesCarte, "maximum", lambda self, aile: "85,2 % · s = 26,5", "carte") != [])
vrai_carte = CA.carte


def carte_recoloree(res, et):
    """La carte de la note aux couleurs fausses (chaque maille à 90 %) : une autre échelle que celle de l'écran."""
    vue = vrai_carte(res, et)

    def fab(fs):
        d_ = vue.fabrique(fs)
        corps = [dict(p_, fill=SC.couleur_taux(0.9)) if p_.get("t") == "poly" and p_.get("fill") else p_ for p_ in d_.corps]
        return dataclasses.replace(d_, corps=corps)
    return PL.Vue(vue.titre, fab)


chk("NA5 cassée exprès : la carte de la note à une autre échelle de couleurs que l'écran — le contrôle de la carte rougit",
    casse(CA, "carte", carte_recoloree, "carte") != [])
def _consecutives(lignes):
    """Le regroupement d'avant (NA5 1/3) : seules des coupes CONSÉCUTIVES de même signature partagent un tableau."""
    groupes = []
    for ln in lignes:
        if groupes and groupes[-1].lignes[0].signature() == ln.signature():
            groupes[-1].lignes.append(ln)
        else:
            groupes.append(DS.Groupe([ln]))
    return groupes


E_PIVOT = ETATS["A équilibre, pivot y_c = 20, Δy = 5, u_V = 10 (deux combinaisons sur l'aile verticale)"]
chk("NA5 4/4 cassée exprès : le regroupement d'avant (coupes consécutives) — 3, 4 et ◉ en trois tableaux, le contrôle des "
    "signatures rougit", casse(DS, "regrouper", _consecutives, "chaine", E_PIVOT) != [])
chk("NA5 4/4 cassée exprès : toute la chaîne du moteur imprimée (B : Y′, ya, bras et H, que rien ne lit) — le contrôle des "
    "lignes lues rougit", casse(DS, "_lue", lambda ln, R_: list(ln.chaine), "chaine", ETATS["B, Y = 85"]) != [])
chk("NA5 cassée exprès : la ligne de vérité sans « pas un calcul par éléments finis » — son contrôle rougit",
    casse(SE, "VERITE", SE.VERITE.replace(" : pas un calcul par éléments finis", ""), "verite") != [])

# ---------------------------------------------------------------- 6. comme dans le navigateur
sys.path.insert(0, os.path.join(RACINE, "site", "web"))
try:
    import construire as K  # noqa: E402
finally:
    sys.path.pop(0)
SONDE = r"""
import builtins, json, os, sys
RACINE, STUB, REFUS = {racine!r}, {stub!r}, {refus!r}
sys.path.insert(0, STUB); sys.path.insert(1, RACINE); os.chdir(RACINE)
class Refus:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in REFUS or name == "reportlab.lib._rl_accel":
            raise ImportError("refusé dans le navigateur : " + name)
sys.meta_path.insert(0, Refus())
lus = set(); _open = builtins.open
def espion(f, *a, **k):
    try: lus.add(os.path.abspath(f))
    except Exception: pass
    return _open(f, *a, **k)
builtins.open = espion
def depot():
    mods = {{os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}}
    return {{os.path.relpath(f, RACINE) for f in mods | lus if f.startswith(RACINE + os.sep) and not f.endswith(".pyc")}}
from acier.corniere import moteur as MO
from api_web import dessin_corniere as DC
with _open({etats!r}, encoding="utf-8") as f:
    etats = json.load(f)
for e in etats:
    for c in e["cornieres"]:
        DC.vues(MO.verifier(c))
ecran = depot()
numpy_ecran = "numpy" in sys.modules
from api_web import note_corniere as NC
sorties = [NC.fichier(e, {infos!r})["base64"] for e in etats]
note = depot()
import PIL
print(json.dumps({{"note": sorted(f for f in note - ecran if not f.endswith(".ttf")), "numpy_ecran": numpy_ecran,
                   "numpy": "numpy" in sys.modules, "polices": sorted(os.path.basename(f) for f in lus if f.endswith(".ttf")),
                   "pil": PIL.__file__, "fonttools": "fontTools" in sys.modules,
                   "rl_accel": any(m.split(".")[-1] == "_rl_accel" for m in sys.modules), "sorties": sorties}}))
"""


def sonde(etats, infos):
    dossier = tempfile.mkdtemp()
    try:
        for f in K.NOTE_POLICES:
            shutil.copy(os.path.join(RACINE, "ndc_pdf", "fonts", f), dossier)
        ch = os.path.join(dossier, "etats.json")
        with open(ch, "w", encoding="utf-8") as fh:
            json.dump(etats, fh, ensure_ascii=False)
        code = SONDE.format(racine=RACINE, stub=O.STUB, refus=K.NOTE_REFUS, etats=ch, infos=infos)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=RACINE, env={**os.environ, "NDC_FONT_DIR": dossier})
    finally:
        shutil.rmtree(dossier, ignore_errors=True)
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return {"erreur": p.stderr[-1500:]}
    out["sorties"] = [base64.b64decode(s) for s in out["sorties"]]
    return out


e_nav = [ETATS["A historique (cornière neuve)"], ETATS["deux cornières (A avec a = 100, B avec u_V = 0 et c = 10)"], ETATS["petite L 40×40×4"],
         ETATS["grosse L 250×250×35, équilibre, quatre ancrages"], ETATS["ELS + ELU dans une note"], ETATS["poutre A (160 au-dessus, 120 au-dessous)"]]
infos_nav = {"nom": "relevé", "chantier": "C", "indice": "B", "date": "01/01/2026"}
s = sonde(e_nav, infos_nav)
chk("navigateur : sans fontTools ni accélérateurs C, avec le Pillow factice et les seules polices du paquet, la note se fait (dont ELS + ELU, poutre)",
    "erreur" not in s and s["fonttools"] is False and s["rl_accel"] is False and s["pil"].startswith(O.STUB), s.get("erreur") or {k: v for k, v in s.items() if k != "sorties"})
if "erreur" not in s:
    cpy = [O.pages(NC.pdf(copy.deepcopy(x), infos_nav)) for x in e_nav]
    chk("navigateur : le texte de chaque page est celui de la note faite en CPython", [O.pages(o) for o in s["sorties"]] == cpy)
    pol = sorted({p for o in s["sorties"] for p in O.polices(o)})
    noms_paquet = {f[:-4] for f in K.NOTE_POLICES}
    chk(f"navigateur : les polices de la note sont celles du paquet (et Helvetica, police standard non embarquée) : {pol}",
        set(pol) <= noms_paquet | {"Helvetica"} and set(s["polices"]) <= set(K.NOTE_POLICES), (pol, s["polices"]))
    chk("navigateur : numpy est déjà chargé par l'écran du module (le catalogue des cornières) — la note ne l'ajoute pas", s["numpy_ecran"] is True)
    moteur = O.fichiers_du_paquet_moteur()      # (les noms de moteur.zip : pas le manifeste, qui porte la version du site)
    # déjà dans le paquet de la note de la poutre (ndc_pdf, le Pillow factice) ou dans un paquet du site empaqueté entier
    # (api_web : construire.PAQUETS_ENTIERS — le paquet du moteur est celui de la dernière construction)
    deja = {f for f in s["note"] if f.startswith(("ndc_pdf/", "site/note_pdf/")) or f.split("/")[0] in K.PAQUETS_ENTIERS}
    hors = sorted(set(s["note"]) - moteur - deja)
    print(f"--   fichiers du dépôt chargés par la note, hors écran, paquet du moteur et paquet de la poutre : {hors}")
    chk("navigateur : ces fichiers sont ceux que note_corniere.FICHIERS déclare, et tous les déclarés sont chargés (le paquet de la note les reçoit)",
        set(hors) <= set(NC.FICHIERS) and all(f in s["note"] for f in NC.FICHIERS), (hors, [f for f in NC.FICHIERS if f not in s["note"]]))
if "corniere" in K.NOTE_PDF:
    octets_zip, _ = K.paquet_note()
    noms = set(zipfile.ZipFile(io.BytesIO(octets_zip)).namelist())
    chk("paquet de la note (note.zip) : il porte les fichiers que la note des cornières déclare", all(f in noms for f in NC.FICHIERS),
        [f for f in NC.FICHIERS if f not in noms])
else:
    print("--   paquet de la note : « corniere » n'est pas encore dans construire.NOTE_PDF — contrôle en attente de l'intégration")

# ---------------------------------------------------------------- la bande 95–100 % sans les taux (étape 5, S3 point 11)
def _note_a(r_kn):
    """La cornière neuve sous R = ``r_kn`` : (son taux en %, sa note sans les taux)."""
    e_ = COR.nouvel_etat()
    err_ = COR.modifier(e_, ["R"], r_kn)
    assert err_ is None, err_
    return COR.resultat(e_)["resume"]["taux"], note(e_, dict(INFOS, sans_taux=True))[0]


(t_bande, o_bande), (t_bas, o_bas) = _note_a("40,1"), _note_a("22,5")
chk(f"S3 point 11 : sans les taux, une cornière à {t_bande} % se dit et se colore comme à {t_bas} % — ni « attention », ni une autre "
    "couleur de la pastille", 95 <= t_bande <= 100 and t_bas < 95 and not O.ecarts_bande(o_bande, o_bas), O.ecarts_bande(o_bande, o_bas))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
