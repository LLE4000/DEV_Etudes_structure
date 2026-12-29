# -*- coding: utf-8 -*-
"""La rubrique « BOULONS » de la Bibliothèque Acier (révision du 01/12/2026 : api_web/biblio_boulons.py, son moteur
acier/boulonnerie.py, ses dessins api_web/dessin_biblio_boulon.py ; docs/site/BIBLIOTHEQUES.md § 2.3), vérifiée en
Python ordinaire. La suite sœur de tests/test_api_web_bibliotheque_acier.py.

1. La recette du propriétaire (§ 6) : M20 8.8, un plan dans le filetage, γ_M2 = 1,25 — F_v,Rd = 94,08 kN, F_t,Rd =
   141,12 kN ; 40/60 → interaction 0,729 ; 47,04/98,784 → 1,000 (vérifié) ; 75/50 → interaction 1,050 en échec, les deux
   rapports simples sous 1 ; 0/150 → échec en traction, l'interaction sous 1 ; 10.9 : la géométrie ne bouge pas, les
   résistances suivent la classe. Précontraint M20 8.8, un plan de frottement, trou normal, μ = 0,30, catégorie B :
   F_p,C = 137,20 kN, γ_M3,ser = 1,10, 37,42 kN sans traction, 33,05 kN avec 20 kN ; catégorie C (γ_M3 = 1,25) ; μ manquant
   → « À compléter ». Chaque valeur recalculée ICI, à part, depuis le fichier acier/donnees/bibliotheques.json.
2. Le verdict : en attente tant qu'un effort manque (0 est un effort ; un texte illisible ou négatif le laisse en
   attente et le dit) ; précision complète, sans tolérance ; assez de décimales près de 1 pour que le nombre écrit et le
   verdict se lisent ensemble ; limité au boulon, avec les autres vérifications du module Assemblages et son lien.
3. R2 — les copies NOMMÉES liées : γ_M3 et γ_M3,ser = les défauts des six moteurs d'assemblage ; α_v = 0,6 dans la tige
   = la règle du moteur du plat d'âme (filet « Non ») ; F_s,Rd (avec la réduction 0,8·F_t,Ed) et l'interaction = les
   contrôles « gl » et « bvt » du moteur de la platine d'about ; d_2 des rondelles = d_w de la bibliothèque = la table du
   module Cornières ; le pas de chaque diamètre retrouve A_s du fichier (ISO 898-1, à 0,5 %) ; le surplat de l'écrou est
   celui de la tête quand les deux sont renseignés ; d_m tombe entre le surplat et le sur-angles.
4. Les cotes : celles du site, celles que deux tables publiées concordantes donnent, « non renseignée » sinon, avec la
   raison (M12 : s ; M22, M27 : k et s ; ISO 4017 : k ; b ; h ; EN 14399 : tout sauf d, d_0, p).
5. L'écran : la matrice diamètre × classe (8 × 4 ; en précontraint 8 × 2) dont CHAQUE case choisit le boulon ET la
   classe (axes « lc ») ; les anciennes adresses (boulon, classe, vue = boulons | classes) relues telles quelles ; la
   fiche (les deux vues, A, A_s, f_yb, f_ub, F_t,Rd, F_v,Rd, la référence produit, la série) ; « Agrandir la fiche » (toutes
   les cotes) ; « Classiques | Précontraints », Classiques au départ, le texte imposé mot pour mot ; échappement ; la vue
   de tête lisible (le texte de d_2 sous le cercle, l'axe arrêté avant lui) ; chaque texte de cote dans la viewBox de
   son dessin, aucun sur un autre, aucun barré par un trait de cote, de rappel ou d'axe (8 diamètres, L de 30 à 500 mm,
   ISO 4014 et 4017, filetage et tige, classique et précontraint, aperçu et « Agrandir » ; estimé ici, mesuré à l'écran
   par site/web/verifier_site.js) ; le marquage de la tête = la case choisie ; la fiche figée relue strictement
   (api_web/fiches.relire) ; (24/12/2026) chaque système précontraint ne propose que les classes de sa norme (HR 8.8 et 10.9,
   HV 10.9), une autre est dite et remplacée, le moteur la refuse.
6. Mutations : chaque formule du tableau 3.4 et du §3.9 altérée (1,4 → 1,5 ; somme → max ; ≤ → < ; 0,8 → 1,0 ; γ_M3 et
   γ_M3,ser échangés ; 0,7 → 0,75 ; α_v de la tige ; le manque lu comme 0 ; trois décimales fixes) fait rougir la recette ;
   le dessin d'avant le correctif de la vue de tête fait rougir sa lisibilité ; une emprise qui oublie les textes fait
   sortir des cotes du dessin ; le texte de k centré sans sa borne est barré par le rappel de L.

    /usr/bin/python3.12 tests/test_api_web_bibliotheque_boulons.py
"""
import html
import importlib
import json
import math
import os
import re
import sys
import types

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier import boulonnerie as BO  # noqa: E402
from acier import resistances as RS  # noqa: E402
from acier.corniere import entree as CE  # noqa: E402
from api_web import biblio_acier as B  # noqa: E402
from api_web import biblio_boulons as BW  # noqa: E402
from api_web import dessin_biblio_boulon as DBB  # noqa: E402
from api_web import fiches as FI  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def texte(h: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", h or ""))).strip()


def sel(attr: str) -> dict:
    return json.loads(html.unescape(attr))


CUR = re.compile(r'<t[dh][^>]*class="[^"]*\bcur\b[^"]*"')
CASES = re.compile(r'<td([^>]*)data-sel="([^"]*)"', re.S)
PIEGE = '<img src=x onerror=alert(1)>'
with open(os.path.join(RACINE, "acier", "donnees", "bibliotheques.json"), encoding="utf-8") as f:
    FICHIER = json.load(f)
BOULONS = {b["n"]: b for b in FICHIER["boulons"]}
CLASSES = {c["n"]: c for c in FICHIER["classes"]}
GM2 = 1.25


def fv_ici(nom, cl, plan="filet"):
    """F_v,Rd recalculé ici (kN) : α_v · f_ub · A / γ_M2 — A_s et α_v de la classe dans le filetage, A et 0,6 dans la tige."""
    b, c = BOULONS[nom], CLASSES[cl]
    return (c["av"] if plan == "filet" else 0.6) * c["fub"] * (b["As"] if plan == "filet" else b["A"]) / GM2 / 1000


def ft_ici(nom, cl):
    return 0.9 * CLASSES[cl]["fub"] * BOULONS[nom]["As"] / GM2 / 1000


def outil(out) -> str:
    """Le texte de l'outil de la fiche (vérification ou glissement)."""
    h = out["tableau"]
    return texte(h[h.index('<section class="bbl-outil"'):])


def controles(out) -> dict:
    """{cle: (η écrit, verdict écrit, état)} des contrôles de l'outil « Vérifier un boulon »."""
    h = out["tableau"]
    res = {}
    for etat, cle, eta, vd in re.findall(r'<tr class="(\w+)[^"]*" data-controle="(\w+)"><th>[^<]*</th><td class="eta">([^<]*)</td><td class="vd">(.*?)</td>', h):
        res[cle] = (eta, texte(vd), etat)
    return res


def verdict(out) -> str:
    h = out["tableau"]
    i = h.index('<div class="bbl-vd">')
    return texte(h[i:h.index("</div>", i)])


def M(**p):
    return B.consulter("boulons", p)


# ============================================================================================ 1. la recette
print("=== 1 · La recette du propriétaire (§ 6)")
r20 = BO.resistances("M20", "8.8", GM2)
chk("M20 8.8, un plan dans le filetage, γ_M2 = 1,25 : F_v,Rd = 94,08 kN et F_t,Rd = 141,12 kN (moteur = calcul fait ici, à 1e-9)",
    abs(r20["Fv_Rd"] - 94.08) < 1e-9 and abs(r20["Ft_Rd"] - 141.12) < 1e-9 and abs(fv_ici("M20", "8.8") - 94.08) < 1e-9, r20)
o = M(boulon="M20", classe="8.8")
chk("l'écran écrit F_v,Rd = 94,08 kN et F_t,Rd = 141,12 kN (fiche et bande), γ_M2 = 1,25",
    "94,08 kN" in texte(o["tableau"]) and "141,12 kN" in texte(o["tableau"]) and "94,08" in texte(o["bande"]) and "141,12" in texte(o["bande"])
    and "γM2 = 1,25" in texte(o["tableau"]), texte(o["bande"]))
RECETTE = [  # (F_v,Ed, F_t,Ed) → (η cisaillement, η traction, η interaction écrits, état de chacun, verdict, gouvernant)
    ("40", "60", ("0,425", "0,425", "0,729"), ("ok", "ok", "ok"), "Boulon conforme", "interaction"),
    ("47,04", "98,784", ("0,500", "0,700", "1,000"), ("ok", "ok", "ok"), "Boulon conforme", "interaction"),
    ("75", "50", ("0,797", "0,354", "1,050"), ("ok", "ok", "nok"), "Boulon non conforme", "interaction"),
    ("0", "150", ("0,000", "1,063", "0,759"), ("ok", "nok", "ok"), "Boulon non conforme", "traction"),
]


def recette() -> list:
    """Les écarts à la recette, rendus par l'écran (une liste vide : la recette passe)."""
    ec = []
    for fv, ft, etas, etats, vd, gouv in RECETTE:
        out = M(boulon="M20", classe="8.8", Fv=fv, Ft=ft)
        c = controles(out)
        lu = tuple(c.get(k, ("?",))[0] for k in ("cisaillement", "traction", "interaction"))
        et = tuple(c.get(k, ("", "", "?"))[2] for k in ("cisaillement", "traction", "interaction"))
        v = verdict(out)
        if lu != etas or et != etats or not v.startswith(vd) or f"{gouv}." not in v:
            ec.append((fv, ft, lu, et, v))
    return ec


ec = recette()
chk("40/60 → interaction 0,729 · 47,04/98,784 → 1,000 vérifié · 75/50 → 1,050 en échec (0,797 et 0,354 sous 1) · 0/150 → "
    "échec en traction (1,063), interaction 0,759 sous 1 — chaque contrôle séparé, le verdict et le gouvernant", not ec, ec)
v = BO.verifier(47.04, 98.784, r20["Fv_Rd"], r20["Ft_Rd"])
chk("47,04/98,784 : l'interaction vaut 1 en précision complète (avant arrondi) et passe (η ≤ 1, sans tolérance)",
    v["controles"][2]["eta"] == 1.0 and v["etat"] == "ok", v)
o40 = M(boulon="M20", classe="8.8", Fv="40", Ft="60")
chk("40/60 : les valeurs remplacées dans les trois formules (40 / 94,08 ; 60 / 141,12 ; 40 / 94,08 + 60 / (1,4 × 141,12) = 0,425 + 0,304)",
    all(s in outil(o40) for s in ("= 40 / 94,08", "= 60 / 141,12", "= 40 / 94,08 + 60 / (1,4 × 141,12) = 0,425 + 0,304"))
    and "Taux gouvernant : 0,729 (72,9 %), interaction" in outil(o40), outil(o40)[:600])
o10 = M(boulon="M20", classe="10.9")
cot = lambda out: re.findall(r'<table class="bib-pq-t bbl-cotes">.*?</table>', out["pourquoi"], re.S)  # noqa: E731
chk("10.9 : la géométrie (toutes les cotes, les deux vues) ne bouge pas ; F_v,Rd = 98,00 kN (α_v = 0,5) et F_t,Rd = 176,40 kN, "
    "f_yb 900, f_ub 1 000",
    cot(o10) == cot(o) and BO.cotes("M20") == BO.cotes("M20") and re.findall(r"<svg id=\"bbl_cote\".*?</svg>", o10["tableau"], re.S) == re.findall(r"<svg id=\"bbl_cote\".*?</svg>", o["tableau"], re.S)
    and abs(BO.resistances("M20", "10.9", GM2)["Fv_Rd"] - fv_ici("M20", "10.9")) < 1e-9 and "98,00 kN" in texte(o10["tableau"])
    and "176,40 kN" in texte(o10["tableau"]) and "900 MPa" in texte(o10["tableau"]) and "1 000 MPa" in texte(o10["tableau"]).replace(" ", " "))
fp = BO.precontrainte("M20", "8.8")
gB = BO.glissement("B", fp, 1.0, 1, 0.30, None, 0.0)
gB20 = BO.glissement("B", fp, 1.0, 1, 0.30, None, 20.0)
gC = BO.glissement("C", fp, 1.0, 1, 0.30, None, 0.0)
gC20 = BO.glissement("C", fp, 1.0, 1, 0.30, None, 20.0)
FP_ICI = 0.7 * 800 * 245 / 1000
chk("précontraint M20 8.8, 1 plan, trou normal, μ = 0,30, catégorie B (γ_M3,ser = 1,10) : F_p,C = 137,20 kN ; 37,42 kN sans traction ; "
    "33,05 kN avec 20 kN (recalculés ici)",
    abs(fp - FP_ICI) < 1e-9 and abs(gB["Fs_Rd"] - 0.3 * FP_ICI / 1.1) < 1e-9 and abs(gB20["Fs_Rd"] - 0.3 * (FP_ICI - 16) / 1.1) < 1e-9
    and f"{gB['Fs_Rd']:.2f}" == "37.42" and f"{gB20['Fs_Rd']:.2f}" == "33.05" and gB["gamma"] == 1.10, (fp, gB, gB20))
chk("catégorie C, séparément : γ_M3 = 1,25 → 32,93 kN sans traction, 29,09 kN avec 20 kN (ELU)",
    gC["gamma"] == 1.25 and abs(gC["Fs_Rd"] - 0.3 * FP_ICI / 1.25) < 1e-9 and abs(gC20["Fs_Rd"] - 0.3 * (FP_ICI - 16) / 1.25) < 1e-9
    and f"{gC20['Fs_Rd']:.2f}" == "29.09", (gC, gC20))
oB = M(mode="precontraints", boulon="M20", classe="8.8", mu="0,30", Fvg="30", Ftg="20")
oC = M(mode="precontraints", boulon="M20", classe="8.8", mu="0,30", Fvg="30", Ftg="20", categorie="C")
chk("l'écran (catégorie B) écrit F_p,C = 137,20 kN, γM3,ser = 1,10, 37,42 kN sans traction, 33,05 kN avec 20 kN, le taux 30 / 33,05 = 0,908",
    all(s in outil(oB) for s in ("137,20 kN", "γM3,ser", "1,10", "37,42 kN", "33,05 kN", "= 30 / 33,05", "0,908", "Glissement vérifié"))
    and "33,05" in texte(oB["bande"]), outil(oB)[:900])
chk("l'écran (catégorie C) écrit γM3 = 1,25, 32,93 kN et 29,09 kN, le taux 30 / 29,09 = 1,031 en échec",
    all(s in outil(oC) for s in ("γM3", "1,25", "32,93 kN", "29,09 kN", "1,031", "Glissement non vérifié")) and "γM3,ser" not in outil(oC), outil(oC)[:900])
oM = M(mode="precontraints", boulon="M20", classe="8.8", Fvg="30", Ftg="20")
chk("μ manquant → « À compléter » (statut c), aucune résistance au glissement donnée, la bande dit « à compléter (μ) »",
    "À compléter" in outil(oM) and "μ" in outil(oM) and "37,42" not in outil(oM) and "à compléter (μ)" in texte(oM["bande"])
    and BO.glissement("B", fp, 1.0, 1, None, 30, 20)["etat"] == "completer", outil(oM)[:500])
oK = M(mode="precontraints", boulon="M20", classe="8.8", mu="0,3", trou="autre", Fvg="30", Ftg="0")
chk("un trou surdimensionné ou oblong sans k_s saisi (une donnée de géométrie) → « À compléter » ; k_s saisi → calculé",
    "À compléter" in outil(oK) and "ks" in outil(oK).replace(" ", "")
    and "Glissement vérifié" in outil(M(mode="precontraints", boulon="M20", classe="8.8", mu="0,3", trou="autre", ks="0,85", Fvg="30", Ftg="0"))
    and BO.glissement("B", fp, None, 1, 0.3, 30, 0)["manques"] == ["k_s"] and BO.glissement("B", fp, 1.0, None, 0.3, 30, 0)["manques"] == ["n"], outil(oK)[:400])
chk("une traction qui décomprime tout le paquet ne laisse aucun frottement : F_s,Rd = 0, jamais négatif", BO.Fs_Rd(1, 1, 0.3, fp, 1.1, 1e6) == 0.0)

# ============================================================================================ 2. le verdict
print("\n=== 2 · Le verdict : en attente, précision, décimales, limité au boulon")
for fv, ft, manque in (("", "60", "Fv,Ed"), ("40", "", "Ft,Ed"), ("", "", "Fv,Ed et Ft,Ed")):
    out = M(boulon="M20", classe="8.8", Fv=fv, Ft=ft)
    chk(f"efforts « {fv} » / « {ft} » : verdict EN ATTENTE (saisir {manque}), aucun « conforme » ; l'interaction en attente",
        verdict(out).startswith("En attente") and f"Saisir {manque}" in verdict(out) and "onforme" not in verdict(out)
        and controles(out)["interaction"][2] == "att" and out["message"] is None, verdict(out))
o00 = M(boulon="M20", classe="8.8", Fv="0", Ft="0")
chk("0 et 0 saisis : deux efforts EXPLICITES — le verdict est rendu (conforme, η = 0,000)", verdict(o00).startswith("Boulon conforme")
    and controles(o00)["interaction"][0] == "0,000", verdict(o00))
for brut in ("-5", "abc", "1_0", PIEGE):
    out = M(boulon="M20", classe="8.8", Fv=brut, Ft="60")
    chk(f"F_v,Ed « {brut[:12]} » (illisible ou négatif) : en attente, le message le dit, le texte reste dans le champ (échappé)",
        verdict(out).startswith("En attente") and "« F_v,Ed » « " in (out["message"] or "") and out["params"]["Fv"] == brut[:BW.EFFORT_MAX_TXT]
        and PIEGE not in out["tableau"] and html.escape(brut[:BW.EFFORT_MAX_TXT], quote=True) in out["tableau"], (out["message"], out["params"].get("Fv")))
refus = []
for x in (-1.0, math.inf, math.nan):
    try:
        BO.verifier(x, 0.0, 1.0, 1.0)
        refus.append(x)
    except ValueError:
        pass
chk("moteur : F_v,Ed = −1, ∞, NaN → ValueError (rien n'est vérifié avec un effort invalide)", not refus, refus)
chk("η écrit avec ASSEZ de décimales : 1 → « 1,000 » ; 1,0003 → « 1,0003 » ; 1,0000004 → « 1,0000004 » ; 0,99996 → « 1,000 » (≤ 1, "
    "vérifié) ; en pour cent, 1,0003 → « 100,03 % »",
    BW.eta_txt(1.0) == "1,000" and BW.eta_txt(1.0003) == "1,0003" and BW.eta_txt(1.0000004) == "1,0000004" and BW.eta_txt(0.99996) == "1,000"
    and BW.pct_txt(1.0003) == "100,03 %" and BW.pct_txt(0.7288) == "72,9 %", (BW.eta_txt(1.0003), BW.pct_txt(1.0003)))
# un cas à 1,0003 rendu par l'écran : le nombre écrit et le verdict se lisent ensemble
fv_lim = 1.0003 * r20["Fv_Rd"]
oL = M(boulon="M20", classe="8.8", Fv=repr(fv_lim), Ft="0")
chk("F_v,Ed = 1,0003 · F_v,Rd : « 1,0003 » et « > 1 · dépassé », boulon non conforme (jamais « 1,000 » en échec)",
    controles(oL)["cisaillement"][:2] == ("1,0003", "> 1 · dépassé") and verdict(oL).startswith("Boulon non conforme"), controles(oL))
chk("le verdict ne porte que sur le boulon : il le dit, nomme les autres vérifications de l'assemblage (pression diamétrale, pinces et "
    "entraxes, poinçonnement, arrachement, répartition dans le groupe) et mène au module Assemblages",
    "ne porte que sur le boulon" in outil(o40) and all(s in outil(o40) for s in ("pression diamétrale", "pinces et entraxes", "poinçonnement",
                                                                                 "arrachement", "répartition des efforts dans le groupe"))
    and 'href="assemblages"' in o40["tableau"] and "effet de levier" in outil(o40), outil(o40)[-500:])
chk("plan dans la tige : α_v = 0,6 et A (et non A_s) — F_v,Rd = 120,65 kN pour M20 8.8 ; la phrase et le contrôle le disent",
    "120,65 kN" in texte(M(boulon="M20", classe="8.8", plan="tige")["tableau"]) and abs(BO.resistances("M20", "8.8", GM2, "tige")["Fv_Rd"] - fv_ici("M20", "8.8", "tige")) < 1e-9
    and "1 plan dans la tige" in outil(M(boulon="M20", classe="8.8", plan="tige")))

# ============================================================================================ 3. R2
print("\n=== 3 · R2 : les copies nommées, liées")
MODULES = ("poutre_poutre.plat_ame", "poutre_poutre.doubles_cornieres", "poutre_poutre.platine_about", "poutre_poteau.plat_ame_poteau",
           "poutre_poteau.doubles_cornieres_poteau", "poutre_poteau.platine_about_poteau")
defs = {m: importlib.import_module(f"acier.assemblages.{m}.entrees").defaults() for m in MODULES}
chk("γ_M3 = 1,25 et γ_M3,ser = 1,10 de la rubrique = les défauts gamma_M3 et gamma_M3s des six moteurs d'assemblage (et γ_M2 = leur gamma_M2)",
    all(d["gamma_M3"] == BO.GAMMA_M3 and d["gamma_M3s"] == BO.GAMMA_M3_SER and d["gamma_M2"] == GM2 for d in defs.values()), {m: (d["gamma_M3"], d["gamma_M3s"]) for m, d in defs.items()})
from acier.assemblages.poutre_poutre.plat_ame import moteur as PA  # noqa: E402
u = dict(defs["poutre_poutre.plat_ame"], filet="Non")
Rp = PA.compute(u)
chk("α_v = 0,6 dans la tige = la règle du moteur du plat d'âme (filet « Non ») : son F_v,Rd (M20 8.8, A) = celui de la rubrique",
    Rp.a_v == BO.ALPHA_V_TIGE and abs(Rp.Fv_Rd - BO.resistances(u["boulon_u"], u["classe_boulon"], u["gamma_M2"], "tige")["Fv_Rd"]) < 1e-9, (Rp.a_v, Rp.Fv_Rd))
from acier.assemblages.poutre_poutre.platine_about import moteur as PL  # noqa: E402
lies = []
for cat, gam in (("C", "gamma_M3"), ("B", "gamma_M3s")):
    u = dict(defs["poutre_poutre.platine_about"], cat=cat, N_Ed=60.0, mu_s=0.3, k_ser=1)
    R = PL.compute(u)
    fs = BO.Fs_Rd(u["k_s"], 1, u["mu_s"], R.Fp_C, u[gam], R.Ft_Ed)
    g = BO.glissement(cat, R.Fp_C, u["k_s"], 1, u["mu_s"], None, R.Ft_Ed)
    if not (R.ck["gl"].active and abs(R.ck["gl"].Rd - fs) < 1e-12 and abs(g["Fs_Rd"] - fs) < 1e-12 and R.Ft_Ed > 0):
        lies.append((cat, R.ck["gl"].Rd, fs, g["Fs_Rd"]))
    if abs(R.ck["bvt"].Ed - BO.interaction_vt(R.Fv_Ed, R.Fv_Rd, R.Ft_Ed, R.Ft_Rd)) > 1e-12:
        lies.append(("bvt", R.ck["bvt"].Ed))
chk("F_s,Rd (réduction 0,8·F_t,Ed, γ_M3 en C, γ_M3,ser en B) et l'interaction du tableau 3.4 = les contrôles « gl » et « bvt » du moteur de la "
    "platine d'about (M20 8.8, N_Ed = 60 kN)", not lies, lies)
pas_as = {n: math.pi / 4 * ((2 * b["d"] - 1.8764 * BO.PAS[int(b["d"])]) / 2) ** 2 for n, b in BOULONS.items()}
chk("le pas de chaque diamètre retrouve A_s du fichier (ISO 898-1 : A_s = π/4 · ((d_2 + d_3)/2)², d_2 = d − 0,6495 p, d_3 = d − 1,2269 p), à 0,5 % "
    "— un troisième recoupement du pas",
    all(abs(pas_as[n] / b["As"] - 1) < 0.005 for n, b in BOULONS.items()), {n: round(pas_as[n] / BOULONS[n]["As"], 4) for n in BOULONS})
chk("d_2 des rondelles = d_w de la bibliothèque des assemblages = la table des rondelles du module Cornières (ISO 7089), pour les huit boulons",
    all(c["valeur"] == float(BOULONS[n]["dw"]) == CE.RONDELLES[int(BOULONS[n]["d"])][0][0]
        for n in BOULONS for c in BO.cotes(n) if c["cle"] == "d2"))
chk("le surplat de l'écrou ISO 4032 est celui de la tête quand les deux sont renseignés ; d_m tombe entre 1,04 et 1,07 fois le surplat",
    all(BO.ECROU_4032["s"][d] == s for d, s in BO.TETE["4014"]["s"].items())
    and all(1.04 < float(BOULONS[f"M{d}"]["dm"]) / s < 1.07 for d, s in BO.ECROU_4032["s"].items()))
chk("les cotes écrites sont celles des huit diamètres du fichier, rien d'autre (seulement les valeurs utiles)",
    set(BO.PAS) == {int(b["d"]) for b in BOULONS.values()} and set(BO.ECROU_4032["m"]) == set(BO.PAS)
    and set(BO.TETE["4014"]["k"]) <= set(BO.PAS) and set(BO.TETE["4014"]["s"]) <= set(BO.PAS))

# ============================================================================================ 4. les cotes
print("\n=== 4 · Les cotes : sourcées, ou « non renseignée » avec la raison")
NR_ATTENDUES = {("M12", "4014"): {"s", "b", "h"}, ("M20", "4014"): {"b", "h"}, ("M22", "4014"): {"k", "s", "b", "h"},
                ("M27", "4014"): {"k", "s", "b", "h"}, ("M36", "4014"): {"k", "b", "h"}, ("M20", "4017"): {"k", "b", "h"},
                ("M12", "4017"): {"k", "s", "b", "h"}}
ec = []
for (n, vis), attendu in NR_ATTENDUES.items():
    cs = BO.cotes(n, vis)
    nr = {c["cle"] for c in cs if c["valeur"] is None}
    if nr != attendu or not all(c["raison"] for c in cs if c["valeur"] is None):
        ec.append((n, vis, sorted(nr)))
chk("non renseignées : b et h toujours ; s du M12 (deux tables divergent) ; k et s des M22 et M27 (une seule table) ; k du M36 et de "
    "l'ISO 4017 (divergence) — chacune avec sa raison", not ec, ec)
pre = BO.cotes("M20", "4014", precontraint=True)
chk("ensemble précontraint EN 14399 : seules d, p et d_0 sont renseignées, le reste dit « aucune table des ensembles EN 14399 »",
    {c["cle"] for c in pre if c["valeur"] is not None} == {"d", "p", "d0"} and all("EN 14399" in c["raison"] for c in pre if c["valeur"] is None))
chk("M20 ISO 4014 : k = 12,5 ; s = 30 ; m = 18 ; s (écrou) = 30 ; p = 2,5 ; d_2 = 37 ; d_m = 31,8 ; d_0 = 22 (le site et deux tables)",
    {c["cle"]: c["valeur"] for c in BO.cotes("M20")} == {"d": 20.0, "p": 2.5, "d0": 22.0, "k": 12.5, "s": 30.0, "b": None, "m": 18.0, "s_e": 30.0,
                                                          "d2": 37.0, "h": None, "dm": 31.8})
oG = M(boulon="M22")
chk("« Agrandir la fiche » écrit TOUTES les cotes (11 lignes), une non renseignée l'est en toutes lettres avec sa raison, les deux vues en grand",
    cot(oG) and cot(oG)[0].count("<tr") == 11 and texte(cot(oG)[0]).count("non renseignée") == 4 and "une seule table publiée la donne" in texte(oG["pourquoi"])
    and 'id="bbl_cote_g"' in oG["pourquoi"] and 'id="bbl_tete_g"' in oG["pourquoi"], texte(oG["pourquoi"])[:300])
chk("la fiche le dit SCHÉMA quand une cote dessinée n'est pas renseignée (M22 : k, s, h) ; la vue de côté porte d, d_0, d_2, L, m, p et « k n.r. »",
    "Schéma" in texte(oG["tableau"]) and all(s in texte(oG["tableau"]) for s in ("d = 22", "d0 = 24", "d2 = 39", "L = 80", "m = 19,4", "p = 2,5", "k n.r.")),
    texte(oG["tableau"])[:300])

# ============================================================================================ 5. l'écran
print("\n=== 5 · L'écran : matrice, anciennes adresses, fiche, précontraints")
o0 = B.consulter("boulons", {})
chk("par défaut : « Classiques », M16 8.8 (l'ancien défaut), la matrice, aucun message",
    o0["params"]["mode"] == "classiques" and o0["params"]["boulon"] == "M16" and o0["params"]["classe"] == "8.8" and o0["params"]["vue"] == "boulons"
    and o0["message"] is None and 'class="on" data-valeur="classiques"' in o0["barre"], o0["params"])
tete = re.findall(r'<th class="k"[^>]*><b>([^<]+)</b>', o0["tableau"])
lignes = re.findall(r'<tr(?: class="on")?><th class="nm">(M\d+)<small>', o0["tableau"])
chk("la matrice : le diamètre en ligne (M12 … M36, ceux du fichier), la classe 4.6 · 5.6 · 8.8 · 10.9 en colonne, data-axes « lc »",
    tete == ["4.6", "5.6", "8.8", "10.9"] and lignes == list(BOULONS) and 'data-axes="lc"' in o0["tableau"], (tete, lignes))
rates = []
cases = CASES.findall(o0["tableau"])
for _a, s in cases:
    d = sel(s)
    o2 = B.consulter("boulons", {**o0["params"], **d})
    cur = [sel(x) for a_, x in CASES.findall(o2["tableau"]) if re.search(r'class="[^"]*\bcur\b', a_)]
    if set(d) != {"boulon", "classe"} or len(cur) != 1 or cur[0] != d or o2["params"]["boulon"] != d["boulon"] or o2["params"]["classe"] != d["classe"]:
        rates.append((d, cur))
chk(f"chacune des {len(cases)} cases choisit le boulon ET la classe en un clic, et s'allume seule (une case, une sélection)", len(cases) == 32 and not rates, rates[:3])
valeurs = []
for b_ in FICHIER["boulons"]:
    for c_ in FICHIER["classes"]:
        attendu = f'<b>{f"{fv_ici(b_["n"], c_["n"]):.2f}".replace(".", ",")}</b><small>{f"{ft_ici(b_["n"], c_["n"]):.2f}".replace(".", ",")}</small>'
        if attendu not in re.sub(r"[ ]", "", o0["tableau"]):
            valeurs.append((b_["n"], c_["n"], attendu))
chk("chaque case porte F_v,Rd (en gras) et F_t,Rd, recalculés ici depuis le fichier", not valeurs, valeurs[:3])
anc = B.consulter("boulons", {"boulon": "M20", "classe": "10.9", "vue": "classes"})
anc2 = B.consulter("boulons", {"boulon": "M24", "classe": "5.6", "vue": "boulons"})
cur_cl = [sel(x) for a_, x in CASES.findall(anc["tableau"]) if re.search(r'class="[^"]*\bcur\b', a_)]
chk("une ADRESSE D'AVANT (« boulon=M20&classe=10.9&vue=classes ») se relit telle quelle : même rubrique, M20 et 10.9 retenus, le tableau des "
    "classes, 10.9 allumée, la fiche du M20 10.9 ; « vue=boulons » ouvre la matrice ; aucun message",
    anc["params"]["boulon"] == "M20" and anc["params"]["classe"] == "10.9" and anc["params"]["vue"] == "classes" and cur_cl == [{"classe": "10.9"}]
    and "M20 · classe 10.9" in texte(anc["tableau"]) and anc["message"] is None and anc2["message"] is None
    and [sel(x) for a_, x in CASES.findall(anc2["tableau"]) if re.search(r'class="[^"]*\bcur\b', a_)] == [{"boulon": "M24", "classe": "5.6"}], (anc["params"], cur_cl))
dim = B.consulter("boulons", {"boulon": "M30", "vue": "dimensions"})
cur_d = [sel(x) for a_, x in CASES.findall(dim["tableau"]) if re.search(r'class="[^"]*\bcur\b', a_)]
chk("le tableau des dimensions reste à portée (vue « Dimensions ») : une ligne par boulon, d, p, d_0, A, A_s, k, s, m, d_2, h, d_m ; « n.r. » et "
    "sa raison au survol ; une ligne choisit le boulon",
    cur_d == [{"boulon": "M30"}] and "n.r." in dim["tableau"] and "561,0" in dim["tableau"] and 'data-axes="l"' in dim["tableau"]
    and "non renseignée" in dim["tableau"], cur_d)
fi = texte(o["tableau"])
chk("la fiche de M20 8.8 : les deux vues (côté cotée, tête hexagonale), A, A_s, f_yb, f_ub, F_t,Rd, F_v,Rd et leurs hypothèses, la série, "
    "la référence produit, « Agrandir la fiche »",
    'id="bbl_cote"' in o["tableau"] and 'id="bbl_tete"' in o["tableau"] and "<polygon" in o["tableau"]
    and all(s in fi for s in ("314,2 mm²", "245,0 mm²", "640 MPa", "800 MPa", "141,12 kN", "94,08 kN", "αv = 0,6", "ISO 4014", "ISO 4032", "ISO 7089",
                              "Vis ISO 4014 – M20 × 80 – 8.8 ; écrou ISO 4032 – M20 ; rondelle ISO 7089 – 20", "Agrandir la fiche")), fi[:400])
chk("la longueur sous tête L règle le dessin et la référence (M20 × 120) ; une vis ISO 4017 le dit (« filetée jusque sous la tête » dans « Agrandir »)",
    "M20 × 120" in texte(M(boulon="M20", longueur="120")["tableau"]) and "filetée jusque sous la tête" in texte(M(boulon="M20", vis="4017")["pourquoi"]))
chk("d_0 (le trou) et d (le boulon) distincts sur la vue de côté ; d_2 (rondelle) et d_m (poinçonnement) distincts sur la vue de tête",
    all(s in fi for s in ("d = 20", "d0 = 22", "d2 = 37", "dm = 31,8")))


def tete_lisible(page: str, ident: str, r: float):
    """La vue de tête ``ident`` : le texte de la cote d_2 (au-dessus de son trait) commence SOUS le cercle de la rondelle
    (rayon ``r``), et l'axe vertical s'arrête avant lui. (Défaut vu sur les captures du 01/12/2026 : le texte mordait le
    cercle et l'axe, centré sur lui, faisait lire « d₂ + 37 ».) Le haut du texte : sa ligne de base moins 0,75 corps."""
    s = re.search(rf'<svg id="{ident}".*?</svg>', page, re.S).group(0)
    t = re.search(r'<text x="0" y="([\d.]+)"[^>]*font-size="([\d.]+)"[^>]*>d<tspan[^>]*>2</tspan>', s)
    axe = [float(a) for a in re.findall(r'<line x1="0" y1="[-\d.]+" x2="0" y2="([-\d.]+)"', s)]      # l'axe vertical, en segments
    haut = float(t.group(1)) - 0.75 * float(t.group(2))
    return (f'<circle cx="0" cy="0" r="{r:g}"' in s and haut > r and bool(axe) and max(axe) < haut), (haut, r, axe)


pG = M(mode="precontraints", boulon="M20")
lis = [tete_lisible(x, i, rr) for x, i, rr in ((o["tableau"], "bbl_tete", 18.5), (o["pourquoi"], "bbl_tete_g", 18.5),
                                               (pG["tableau"], "bbl_tete", 30 * 1.25 / 2), (pG["pourquoi"], "bbl_tete_g", 30 * 1.25 / 2))]
chk("vue de tête lisible : le texte de d_2 (« d2 = 37 », « d2 n.r. ») sous le cercle de la rondelle, l'axe vertical arrêté avant lui — "
    "aperçu et « Agrandir », classique et précontraint", all(ok for ok, _ in lis), [x for _, x in lis])


def boites_textes(svg: str) -> list:
    """Les textes d'un dessin et leurs boîtes, estimées À PART du module des dessins : 0,55 corps par caractère, 0,95
    corps au-dessus de la ligne de base et 0,25 dessous, un texte couché tourné ; sans les reflets du marquage
    (aria-hidden, posés exprès sous leur lettre). [(texte, (x1, y1, x2, y2))]"""
    out = []
    for attrs, contenu in re.findall(r"<text ([^>]*)>(.*?)</text>", svg):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', attrs))
        if a.get("aria-hidden") == "true":
            continue
        x, y, fs = float(a["x"]), float(a["y"]), float(a["font-size"])
        t = html.unescape(re.sub(r"<[^>]+>", "", contenu))
        w = 0.55 * fs * len(t)
        g0, g1 = {"start": (0.0, w), "middle": (-w / 2, w / 2), "end": (-w, 0.0)}[a["text-anchor"]]
        out.append((t, (x - 0.95 * fs, y - g1, x + 0.25 * fs, y - g0) if "rotate(" in a.get("transform", "")
                    else (x + g0, y - 0.95 * fs, x + g1, y + 0.25 * fs)))
    return out


def textes_hors(svg: str) -> list:
    """Les textes d'un dessin qui sortent de sa viewBox (estimés à part ; le navigateur les mesure aussi, getBBox contre
    la viewBox : site/web/verifier_site.js)."""
    vx, vy, vw, vh = map(float, re.search(r'viewBox="([^"]+)"', svg).group(1).split())
    return [(t, [round(v, 1) for v in b], [round(v, 1) for v in (vx, vy, vx + vw, vy + vh)]) for t, b in boites_textes(svg)
            if b[0] < vx or b[1] < vy or b[2] > vx + vw or b[3] > vy + vh]


def textes_superposes(svg: str) -> list:
    """Les paires de textes d'un dessin dont les boîtes se recouvrent (au-delà d'un dixième de corps) : aucune cote
    n'en cache une autre."""
    b = boites_textes(svg)
    return [(t1, t2) for i, (t1, a) in enumerate(b) for t2, c in b[i + 1:]
            if min(a[2], c[2]) - max(a[0], c[0]) > 0.3 and min(a[3], c[3]) - max(a[1], c[1]) > 0.3]


def traits_sur_textes(svg: str) -> list:
    """Les traits de cote et de rappel (leur couleur) qui traversent la boîte d'un texte — sauf le nom du plan de
    cisaillement, posé exprès sur un fond qui les interrompt : aucun trait ne barre une cote."""
    boites = [(t, b) for t, b in boites_textes(svg) if t != "plan de cisaillement"]
    out = []
    for attrs in re.findall(r"<line ([^>]*)/>", svg):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', attrs))
        if a.get("stroke") not in (DBB.RAPPEL, DBB.COTE_TRAIT):
            continue
        x1, y1, x2, y2 = (float(a[c]) for c in ("x1", "y1", "x2", "y2"))
        for t, (bx1, by1, bx2, by2) in boites:
            if abs(x1 - x2) < 1e-9 and bx1 + 0.05 < x1 < bx2 - 0.05 and max(min(y1, y2), by1) + 0.05 < min(max(y1, y2), by2):
                out.append((t, "vertical", round(x1, 1)))
            elif abs(y1 - y2) < 1e-9 and by1 + 0.05 < y1 < by2 - 0.05 and max(min(x1, x2), bx1) + 0.05 < min(max(x1, x2), bx2):
                out.append((t, "horizontal", round(y1, 1)))
    return out


def dessins_durs():
    """Les deux vues, aperçu et « Agrandir », sur 8 diamètres × 4 longueurs × 2 vis × 2 plans × classique ou précontraint,
    la tête marquée comme l'écran la marque (la plus longue marque : « HV 10.9 »)."""
    for nom in BOULONS:
        for pre in (False, True):
            for vis in ("4014", "4017"):
                cs = BO.cotes(nom, vis, pre)
                for grand in (False, True):
                    yield (f"{nom} tête{' précontraint' if pre else ''}{' grand' if grand else ''}",
                           DBB.vue_tete("t", cs, grand, marquage=(nom, "HV 10.9" if pre else "10.9")))
                    for L_ in (30.0, 80.0, 200.0, 500.0):
                        for plan in ("filet", "tige"):
                            yield f"{nom} {vis} L={L_:g} {plan}{' précontraint' if pre else ''}{' grand' if grand else ''}", DBB.vue_cote("c", cs, L_, vis, plan, grand)


def hors_des_dessins() -> list:
    return [(n, h) for n, s in dessins_durs() for h in textes_hors(s)]


hd = hors_des_dessins()
chk("chaque texte de cote tient dans la viewBox de son dessin (estimé à part ; le harnais le mesure à l'écran) — 8 diamètres, L de 30 à 500, "
    "ISO 4014 et 4017, filetage et tige, classique et précontraint, aperçu et « Agrandir »", not hd, hd[:4])
sp = [(n, x) for n, s in dessins_durs() for x in textes_superposes(s)]
chk("aucune cote n'en recouvre une autre (les boîtes des textes, mêmes cas) : longueurs au-dessus, d au bout, renvois sous les pièces, "
    "le marquage dans la tête", not sp, sp[:4])
tr = [(n, x) for n, s in dessins_durs() for x in traits_sur_textes(s)]
chk("aucun trait de cote ni de rappel ne barre un texte de cote (mêmes cas) : le texte de k s'écarte du rappel de L, ceux de m et de L "
    "restent au-dessus du bout de leurs rappels", not tr, tr[:4])
mq = M(boulon="M24", classe="10.9")
mq_p = M(mode="precontraints", boulon="M20", classe="10.9", systeme="hv")


def marques(page: str, ident: str) -> list:
    s = re.search(rf'<svg id="{ident}".*?</svg>', page, re.S).group(0)
    return [html.unescape(t) for t in re.findall(r'<text data-marquage="\d+"[^>]*>([^<]*)</text>', s)]


chk("le MARQUAGE de la tête suit la case choisie : « M24 » et « 10.9 » ; précontraint HV : « M20 » et « HV 10.9 » — la fiche et « Agrandir »",
    marques(mq["tableau"], "bbl_tete") == marques(mq["pourquoi"], "bbl_tete_g") == ["M24", "10.9"]
    and marques(mq_p["tableau"], "bbl_tete") == marques(mq_p["pourquoi"], "bbl_tete_g") == ["M20", "HV 10.9"]
    and BW.marquage(mq["params"] | {"pre": False, "boulon": "M24", "classe": "10.9"}) == ["M24", "10.9"],
    (marques(mq["tableau"], "bbl_tete"), marques(mq_p["tableau"], "bbl_tete")))
p0 = M(mode="precontraints")
chk("« Classiques | Précontraints » : la bascule dans la barre, Classiques au départ ; en précontraint, la matrice n'a que 8.8 et 10.9",
    'data-param="mode"' in o0["barre"] and re.findall(r'<th class="k"[^>]*><b>([^<]+)</b>', p0["tableau"]) == ["8.8", "10.9"])
chk("le texte imposé, MOT POUR MOT : « " + BW.TEXTE_PRECONTRAINT[:50] + "… »",
    BW.TEXTE_PRECONTRAINT == ("Un boulon précontraint est serré de façon contrôlée pour comprimer les pièces. Le frottement entre leurs faces reprend le "
                              "cisaillement jusqu'au glissement. On le choisit notamment lorsqu'un glissement de l'assemblage est à limiter en service ou à l'ELU.")
    and BW.TEXTE_PRECONTRAINT in html.unescape(p0["tableau"]) and BW.TEXTE_PRECONTRAINT not in html.unescape(o0["tableau"]))
p46 = M(mode="precontraints", classe="4.6")
chk("précontraint avec une classe 4.6 (adresse) : dite non précontraignable, 8.8 retenue", p46["params"]["classe"] == "8.8" and "4.6" in (p46["message"] or ""))
# (24/12/2026) un système ne propose que les classes de SA norme : EN 14399-3 (HR) 8.8 et 10.9, EN 14399-4 (HV) 10.9 seulement. Avant,
# « HV, 8.8 » passait sans un mot et la fiche désignait « EN 14399-4 (système HV) – M20 × 80 – 8.8 », un ensemble qui n'existe pas.
CLASSES_NORME = {"hr": ("EN 14399-3", ["8.8", "10.9"]), "hv": ("EN 14399-4", ["10.9"])}


def ecarts_systemes() -> list:
    """Tous les couples (système, classe, boulon) et les trois tableaux : les classes proposées sont celles de la norme, une classe
    absente rend un message et la 10.9 (F_p,C = 0,7·1 000·A_s, recalculé ici), aucune page ne porte la norme HV et la classe 8.8."""
    out = []
    for sy, (norme, cl) in CLASSES_NORME.items():
        for n_ in BOULONS:
            for c_ in CLASSES:
                t = M(mode="precontraints", boulon=n_, classe=c_, systeme=sy, mu="0,4", Fvg="30", Ftg="0", categorie="C")
                page = texte(t["tableau"] + t["bande"] + t["pourquoi"]) + " " + t["fiche"]["texte"]
                proposees = re.findall(r'<th class="k"[^>]*><b>([^<]+)</b>', t["tableau"])
                retenue = c_ if c_ in cl else ("8.8" if sy == "hr" else "10.9")
                fp_ici = f"{0.7 * CLASSES[retenue]['fub'] * BOULONS[n_]['As'] / 1000:.2f}".replace(".", ",")
                dit = (t["message"] or "")
                if (proposees != cl or {sel(x)["classe"] for _a, x in CASES.findall(t["tableau"])} != set(cl) or t["params"]["classe"] != retenue
                        or fp_ici + " kN" not in page or norme not in page or (sy == "hv" and re.search(r"– 8\.8|8\.8 ou", page))
                        or (dit != "") != (c_ not in cl) or (c_ not in cl and (c_ not in dit or f"{retenue} retenue" not in dit))):
                    out.append((sy, n_, c_, proposees, t["params"]["classe"], dit))
        t = M(mode="precontraints", systeme=sy, classe="10.9", vue="classes")
        if {sel(x)["classe"] for _a, x in CASES.findall(t["tableau"])} != set(cl):
            out.append((sy, "tableau des classes"))
    return out


ec_s = ecarts_systemes()
chk("chaque système ne propose que les classes de sa norme (HR : 8.8 et 10.9 ; HV : 10.9), pour les huit boulons ; une autre classe est dite et "
    "remplacée (HV, 8.8 → « 8.8 n'existe pas en système HV », 10.9 retenue, F_p,C du M20 = 171,50 kN) ; aucune page ne désigne « EN 14399-4 … 8.8 »",
    not ec_s and "8.8 n'existe pas en système HV (EN 14399-4 : 10.9) : 10.9 retenue"
    in (M(mode="precontraints", boulon="M20", classe="8.8", systeme="hv")["message"] or ""), ec_s[:3])
refus = []
for f_ in (lambda: BO.precontrainte("M20", "8.8", "hv"), lambda: BO.reference("M20", "8.8", "4014", 80.0, True, "hv"),
           lambda: BO.precontrainte("M20", "4.6"), lambda: BO.reference("M20", "5.6", "4014", 80.0, True, "hr")):
    try:
        refus.append(f_())
    except ValueError:
        pass
chk("le moteur refuse le couple aussi : ni F_p,C ni référence pour « HV, 8.8 », pour 4.6 ou 5.6", not refus
    and BO.reference("M20", "10.9", "4014", 80.0, True, "hv") == "Ensemble vis-écrou-rondelles EN 14399-4 (système HV) – M20 × 80 – 10.9", refus)
chk("en précontraint : les systèmes EN 14399 (HR, HV) proposés, l'aptitude de l'ensemble dite, les autres vérifications requises (tableau 3.2) "
    "et le lien vers l'assemblage", all(s in texte(p0["tableau"]) for s in ("EN 14399-3", "EN 14399-4", "dépend de l'ensemble", "pression diamétrale"))
    and 'href="assemblages"' in p0["tableau"])
cl_ = M(boulon="M24", classe="10.9", longueur="100", Fv="40", Ft="60")
pr_ = M(**{**cl_["params"], "mode": "precontraints", "mu": "0,3"})
re_ = M(**{**pr_["params"], "mode": "classiques"})
chk("passer en précontraint puis revenir garde le boulon, la classe, la longueur et les efforts saisis (les choix encore pertinents)",
    all(x["params"]["boulon"] == "M24" and x["params"]["classe"] == "10.9" and x["params"]["longueur"] == 100.0 for x in (pr_, re_))
    and re_["params"]["Fv"] == 40.0 and re_["params"]["Ft"] == 60.0 and pr_["params"]["mu"] == 0.3 and re_["params"]["mu"] == 0.3,
    (pr_["params"], re_["params"]))
toutes = [M(**p) for p in ({}, {"Fv": "40", "Ft": "60"}, {"vue": "dimensions"}, {"vue": "classes"}, {"mode": "precontraints", "mu": "0,3"},
                           {"mode": "precontraints", "vue": "classes"}, {"plan": "tige", "vis": "4017"})]
chk("chaque champ du cadre et de la barre est relu (data-param ↔ params), une seule case allumée, aucun script en ligne",
    all(set(re.findall(r'data-param="([^"]+)"', t["barre"] + t["tableau"])) <= set(t["params"]) and len(CUR.findall(t["tableau"])) == 1
        and not re.search(r"<script|\son[a-z]+\s*=", "".join(t[k] for k in ("barre", "tableau", "bande", "pourquoi", "sources")), re.I) for t in toutes))
chk("la fiche figée se relit en JSON et nomme la bibliothèque (Bibliothèque Acier, sa version)",
    all(json.loads(json.dumps(t["fiche"])) == t["fiche"] and t["fiche"]["moteur"] == f"{B.TITRE} {B.VERSION}" for t in toutes))


def relue(t) -> bool:
    """La fiche passe la relecture STRICTE des notes (api_web/fiches.relire : clés, textes bornés, 40 paramètres au
    plus) — le format de la Bibliothèque Béton armé, que la Bibliothèque Acier signe aussi."""
    try:
        f = FI.relire({**t["fiche"], "id": "f1", "sorte": "fiche", "bibliotheque": "acier", "rubrique": "boulons", "date": "2026-12-01"})
    except ValueError:
        return False
    return f["texte"] == t["fiche"]["texte"] and len(f["lignes"]) == len(t["fiche"]["lignes"])


chk("la fiche figée passe la relecture stricte des notes (api_web/fiches.relire), outil rendu ou non, classiques et précontraints",
    all(relue(t) for t in toutes + [M(mode="precontraints", boulon="M20", classe="8.8", mu="0,3", Fvg="30", Ftg="20")]))

# ============================================================================================ 6. mutations
print("\n=== 6 · Mutations : chaque formule altérée fait rougir la recette")


def avec(module, nom, valeur, essai):
    garde = getattr(module, nom)
    setattr(module, nom, valeur)
    try:
        return essai()
    finally:
        setattr(module, nom, garde)


def recette_glissement() -> bool:
    """La recette du glissement (B : 37,42 et 33,05 ; C : 32,93 et 29,09 ; F_p,C 137,20) rendue par l'écran."""
    b, c = outil(M(mode="precontraints", boulon="M20", classe="8.8", mu="0,30", Fvg="30", Ftg="20")), \
        outil(M(mode="precontraints", boulon="M20", classe="8.8", mu="0,30", Fvg="30", Ftg="20", categorie="C"))
    return all(s in b for s in ("137,20 kN", "37,42 kN", "33,05 kN")) and all(s in c for s in ("32,93 kN", "29,09 kN"))


chk("la recette du glissement passe telle quelle (contrôle des mutations ci-dessous)", recette_glissement())
interaction_vraie = BO.interaction_vt
MUTATIONS = [
    ("le facteur 1,4 de l'interaction devenu 1,5", lambda: avec(BO, "K_VT", 1.5, recette)),
    ("l'interaction réduite au plus grand des deux rapports (max au lieu de la somme)",
     lambda: avec(BO, "interaction_vt", lambda a, b_, c, d: max(a / b_, c / (1.4 * d)), recette)),
    ("η ≤ 1 devenu η < 1 (47,04/98,784 refusé)", lambda: avec(BO, "_controle", lambda cle, eta: {"cle": cle, "eta": eta, "ok": None if eta is None else bool(eta < 1.0)}, recette)),
    ("F_t,Rd sans le 0,9", lambda: avec(RS, "Ft_Rd", lambda f, a, g: f * a / g / 1000, recette)),
    ("trois décimales fixes (1,0003 écrit « 1,000 » en échec)", lambda: avec(BW, "eta_txt", lambda e: "—" if e is None else BW.C.fr(e, 3),
                                                                            lambda: [] if controles(M(boulon="M20", classe="8.8", Fv=repr(fv_lim), Ft="0"))["cisaillement"][0] == "1,0003" else ["rouge"])),
    ("un effort manquant lu comme 0 (le verdict rendu sans lui)", lambda: avec(BW, "_effort", lambda L, cle: (L.out.__setitem__(cle, 0.0), (0.0, "0"))[1],
                                                                          lambda: [] if verdict(M(boulon="M20", classe="8.8", Ft="60")).startswith("En attente") else ["rouge"])),
]
for nom, essai in MUTATIONS:
    chk(f"mutation « {nom} » : la recette rougit", bool(essai()))
MUTATIONS_G = [
    ("la réduction 0,8 · F_t,Ed devenue 1,0", lambda: avec(BO, "K_GLISSEMENT_TRACTION", 1.0, recette_glissement)),
    ("γ_M3 et γ_M3,ser échangés", lambda: avec(BO, "GAMMA_M3", 1.10, lambda: avec(BO, "GAMMA_M3_SER", 1.25, recette_glissement))),
    ("F_p,C = 0,75 · f_ub · A_s", lambda: avec(RS, "Fp_C", lambda f, a: 0.75 * f * a / 1000, recette_glissement)),
    ("F_s,Rd sans le nombre de plans n", lambda: avec(BO, "Fs_Rd", lambda ks, n, mu, fp_, g, ft=0.0: ks * mu * max(0, fp_ - 0.8 * ft) / g,
                                                       lambda: "Glissement vérifié" in outil(M(mode="precontraints", boulon="M20", classe="8.8", mu="0,30", nf="2", Fvg="70", Ftg="0")))),
]
for nom, essai in MUTATIONS_G:
    chk(f"mutation « {nom} » : la recette du glissement rougit", not essai())
chk("mutation « une seule liste de classes pour HR et HV » (celle d'avant le 24/12/2026) : le contrôle des systèmes rougit",
    bool(avec(BO, "CLASSES_PRECONTRAINTES", {"hr": ("8.8", "10.9"), "hv": ("8.8", "10.9")}, ecarts_systemes)))
chk("mutation « α_v = 0,5 dans la tige » : le lien avec le moteur du plat d'âme rougit",
    avec(BO, "ALPHA_V_TIGE", 0.5, lambda: abs(Rp.Fv_Rd - BO.resistances("M20", "8.8", GM2, "tige")["Fv_Rd"]) > 1e-6))
chk("mutation « sans échappement » : le piège d'un effort (borné à 24 caractères) entre brut dans le cadre — c'est l'échappement qui le retient",
    avec(BW.C, "esc", lambda s: str(s), lambda: PIEGE[:BW.EFFORT_MAX_TXT] in M(Fv=PIEGE)["tableau"]))


def dessins_mutants(*remplacements):
    """Une COPIE du module des dessins où chaque (avant, après) est remplacé — le module lui-même n'est pas touché."""
    chemin = os.path.join(RACINE, "api_web", "dessin_biblio_boulon.py")
    with open(chemin, encoding="utf-8") as fh:
        src = fh.read()
    for a, b in remplacements:
        assert src.count(a) == 1, f"le correctif a changé de forme : la mutation doit suivre ({a})"
        src = src.replace(a, b)
    m = types.ModuleType("api_web._dessin_mutant")
    m.__package__ = "api_web"
    exec(compile(src, chemin, "exec"), m.__dict__)
    return m


def tete_mutante() -> str:
    """La vue de tête du M20 sans le correctif du 01/12/2026 : la cote d_2 à 0,9·u du cercle, l'axe vertical prolongé
    jusqu'à W/2 + 0,4·u."""
    m = dessins_mutants(("y_d2 = d2 / 2 + u * 1.6", "y_d2 = d2 / 2 + u * 0.9"), ("max(s / 2, d2 / 2) + u * 0.15", "W / 2 + u * 0.4"))
    return m.vue_tete("bbl_tete", BO.cotes("M20"))


chk("mutation « la cote d_2 collée au cercle, l'axe vertical prolongé » (le dessin d'avant le correctif) : la lisibilité de la vue de tête rougit",
    not tete_lisible(tete_mutante(), "bbl_tete", 18.5)[0])
k_centre = dessins_mutants(('couleur=NR if P["nr_k"] else ENCRE, borne=-u * 0.3)', 'couleur=NR if P["nr_k"] else ENCRE)'))
chk("mutation « le texte de k centré sur la tête » (sans sa borne) : le rappel de L le traverse — « k = 12,5 » du M20, la lisibilité rougit",
    any(t == "k = 12,5" for t, *_r in traits_sur_textes(k_centre.vue_cote("c", BO.cotes("M20"), 80.0, "4014", "filet", True))))
chk("mutation « les textes hors de l'emprise » (la viewBox des seuls traits, comme avant le correctif) : des textes sortent du dessin — "
    "« L = 80 » du M16 parmi eux, comme à l'écran", avec(DBB._Emprise, "texte", lambda self, *a, **k: None,
                                                       lambda: any(n.startswith("M16 4014 L=80") and t == "L = 80" for n, (t, *_r) in hors_des_dessins())))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
