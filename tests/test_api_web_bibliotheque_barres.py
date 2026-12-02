# -*- coding: utf-8 -*-
"""La rubrique « BARRES » — « Résistance des barres » — de la Bibliothèque Acier (api_web/biblio_barres.py, ses dessins
api_web/dessin_biblio_barre.py ; docs/site/BIBLIOTHEQUES.md § 2.3, révision du 01/12/2026), vérifiée en Python
ordinaire. La suite sœur de tests/test_barres_resistance_moteur.py (les moteurs).

1. La rubrique : le menu (quatrième entrée, son pictogramme), le titre « Résistance des barres », les trois familles
   (« Tige filetée » au départ), la barre (famille, recherche, et le seul choix qui change le calcul : le filetage d'une
   tige, la nuance d'un fer), la fiche figée relue strictement (api_web/fiches.relire).
2. Tige filetée : la matrice 13 × 7 — CHAQUE case recalculée ici (F_t,Rd en gras, F_v,Rd dessous) et elle choisit la tige
   ET la classe ; le filetage non conforme (× 0,85) ; la fiche : « Résistance de calcul à l'ELU », l'applicabilité,
   les trois dessins, la référence, « Vérifier une tige » (l'outil des boulons) — un cas courant (0,853), deux à la
   limite (1,000 vérifiée), un dépassement (1,050), l'attente ; l'inox « À confirmer ».
3. Tige DYWIDAG : les huit références, la charge de service fabricant de chacune (relue dans la brochure), la fiche : la
   charge de service D'ABORD, puis la charge de rupture, le cisaillement « À vérifier selon le montage », le détail (A ·
   f_tk, l'écart « À confirmer », A · 900, le rapport, les accessoires).
4. Fer à béton : les douze diamètres, N_Rd (ELU) et N_ser (méthode du bureau) recalculés, l'ancrage et le lien vers
   Béton › Ancrages (le même Ø), le cisaillement selon le montage (à définir ; joint de reprise : la part de la barre ;
   goujon : à confirmer).
5. Les ÉTIQUETTES ne se mélangent jamais : une famille ne montre que les siennes (aucune ELU chez DYWIDAG, aucune charge de
   service chez une tige ou un fer) ; aucune valeur convertie de l'ELU à l'ELS.
6. La recherche : diamètre, classe ou nuance, référence (« M20 », « 8.8 », « 20 FA », « BE 500 », « 26,5 », « ha16 ») ;
   la sélection suit ; rien trouvé : les familles où elle trouve, « Effacer la recherche » ; échappée.
7. Les dessins : sur TOUTES les tiges, références et diamètres (et les montages d'un fer) — chaque texte dans sa
   viewBox, aucun sur un autre ; les flèches de la traction et du cisaillement ; les cotes (P, d, d₂, d₃, d_s, A_s ; Ø
   nominal et sur filets ; « pas : non publié »).
8. Mutations : chacune fait rougir son contrôle.

    /usr/bin/python3.12 tests/test_api_web_bibliotheque_barres.py
"""
import html
import json
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier import dywidag as DY  # noqa: E402
from acier import tiges as TF  # noqa: E402
from api_web import biblio_acier as B  # noqa: E402
from api_web import biblio_barres as BR  # noqa: E402
from api_web import dessin_biblio_barre as DB  # noqa: E402
from api_web import dessin_biblio_boulon as DBB  # noqa: E402
from api_web import fiches as FI  # noqa: E402
from api_web.icones import ICONES  # noqa: E402
from beton.bibliotheque import fers as FE  # noqa: E402
from beton.bibliotheque import interface as IF  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def texte(h: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", h or ""))).strip()


def M(**p):
    return B.consulter("barres", p)


def fr2(x: float) -> str:
    """Deux décimales à la française, écrites ICI (demi vers le haut sur le nombre arrondi à 1e-9 : aucune valeur de ces
    tableaux n'est à une moitié)."""
    return f"{x + 1e-9:.2f}".replace(".", ",")


PIEGE = '<img src=x onerror=alert(1)>'
GAMMA_M2 = 1.25

# ============================================================================================ 1. la rubrique
print("=== 1 · La rubrique : menu, titre, familles, barre, fiche figée")
o = M()
chk("le menu : la quatrième entrée « Barres », sous-titre « Tiges, DYWIDAG, fers », le pictogramme de la tige filetée",
    re.findall(r'data-rubrique="([^"]+)"', B.menu())[-1] == "barres" and ICONES["tige-filetee"] in B.menu()
    and "Tiges, DYWIDAG, fers" in B.menu() and B.RUBRIQUES[-1] == ("barres", "Barres", "Tiges, DYWIDAG, fers", "tige-filetee"))
chk("le titre de la page : « Résistance des barres » ; la rubrique et la bibliothèque dites", o["titre"] == "Résistance des barres"
    and o["rubrique"] == "barres" and o["bibliotheque"] == "acier" and o["message"] is None)
SEG_FAMILLE = re.compile(r'<div class="seg" data-param="famille">(.*?)</div>')
chk("la barre : « Tige filetée | Tige DYWIDAG | Fer à béton » (Tige filetée au départ), la recherche, le filetage (tige)",
    SEG_FAMILLE.search(o["barre"]) and re.findall(r"<button[^>]*>([^<]*)</button>", SEG_FAMILLE.search(o["barre"]).group(1)) == ["Tige filetée", "Tige DYWIDAG", "Fer à béton"]
    and 'class="on" data-valeur="tige"' in o["barre"] and 'data-param="recherche"' in o["barre"] and 'data-param="filetage"' in o["barre"]
    and 'data-param="nuance"' not in o["barre"], o["barre"][:300])
of = M(famille="fer")
od = M(famille="dywidag")
chk("la barre ne garde que le choix qui change le calcul de la famille : la nuance d'un fer, rien de plus pour DYWIDAG",
    'data-param="nuance"' in of["barre"] and 'data-param="filetage"' not in of["barre"]
    and 'data-param="nuance"' not in od["barre"] and 'data-param="filetage"' not in od["barre"])
chk("chaque paramètre de la barre est relu (data-param ↔ params), pour les trois familles",
    all(set(re.findall(r'data-param="([^"]+)"', x["barre"])) <= set(x["params"]) for x in (o, of, od)))
chk("les paramètres des TROIS familles restent dans l'adresse (on passe de l'une à l'autre sans perdre sa ligne)",
    all({"famille", "tige", "classe", "filetage", "article", "phi", "nuance", "cas", "surface", "alpha", "beton", "adherence", "recherche"} <= set(x["params"])
        for x in (o, of, od)))
relues = []
for x in (o, of, od, M(famille="fer", cas="joint"), M(Fv="40", Ft="60")):
    try:
        FI.relire(x["fiche"])
        relues.append(True)
    except ValueError as e:
        relues.append(str(e))
chk("la fiche figée de chaque famille se relit strictement (api_web/fiches.relire) et porte le moteur de la bibliothèque",
    all(r is True for r in relues) and o["fiche"]["moteur"] == f"{B.TITRE} {B.VERSION}", relues)
chk("une adresse abîmée : chaque paramètre illisible reprend son défaut, et le message le dit",
    M(famille="zzz", tige="M99", classe="9.9", article="99 XX", phi="17", alpha="30")["message"] is not None
    and M(famille="zzz")["params"]["famille"] == "tige" and M(alpha="30", famille="fer", cas="joint")["params"]["alpha"] == 45.0)
chk("« m20 », « 20 », « M 20 » ouvrent la tige M20", all(M(tige=v)["params"]["tige"] == "M20" for v in ("m20", "20", "M 20", 20)))
ex = re.search(r'data-param="recherche"[^>]*placeholder="([^"]*)" data-court="([^"]*)"', o["barre"])
chk("le texte d'exemple de la recherche : entier au PC (« M20 · 8.8 · 20 FA · BE 500 · Ø16 ») ; sa forme courte pour le téléphone, une "
    "barre de chaque famille, 17 caractères au plus (« M20 · 20 FA · Ø16 » — la longue y était coupée)",
    ex is not None and ex.group(1) == BR.EXEMPLE_RECHERCHE == "M20 · 8.8 · 20 FA · BE 500 · Ø16" and ex.group(2) == "M20 · 20 FA · Ø16"
    and len(ex.group(2)) <= 17, ex.groups() if ex else o["barre"][:200])

# ============================================================================================ 2. la tige filetée
print("\n=== 2 · Tige filetée : la matrice, la fiche, « Vérifier une tige »")
CASE = re.compile(r'<td data-voir="\.brs-f" ([^>]*)data-sel="([^"]*)"[^>]*><b>([^<]*)</b><small>([^<]*)</small></td>')
AS = {8: 36.6, 10: 58.0, 12: 84.3, 14: 115.0, 16: 157.0, 18: 192.0, 20: 245.0, 22: 303.0, 24: 353.0, 27: 459.0, 30: 561.0, 33: 694.0, 36: 817.0}
FUB = {"4.6": 400, "4.8": 400, "5.6": 500, "5.8": 500, "6.8": 600, "8.8": 800, "10.9": 1000}
AV = {"4.6": 0.6, "4.8": 0.5, "5.6": 0.6, "5.8": 0.5, "6.8": 0.5, "8.8": 0.6, "10.9": 0.5}


def ecarts_matrice(out, k=1.0) -> list:
    out_ = []
    cases = CASE.findall(out["tableau"])
    if len(cases) != 13 * 7:
        return [("nombre de cases", len(cases))]
    for _a, sel, ft, fv in cases:
        s = json.loads(html.unescape(sel))
        d, c = int(s["tige"][1:]), s["classe"]
        if ft != fr2(k * 0.9 * FUB[c] * AS[d] / GAMMA_M2 / 1000) or fv != fr2(k * AV[c] * FUB[c] * AS[d] / GAMMA_M2 / 1000):
            out_.append((s, ft, fv))
    return out_


chk("la matrice : 13 tiges (M8 à M36) × 7 classes (4.6 à 10.9), CHAQUE case — F_t,Rd en gras, F_v,Rd dessous — recalculée ici (filet roulé)",
    not ecarts_matrice(o), ecarts_matrice(o)[:3])
onc = M(filetage="non_conforme")
chk("filet taillé non conforme : chaque case × 0,85 (§3.6.1(3)), la légende le dit", not ecarts_matrice(onc, 0.85) and "× 0,85" in onc["tableau"], ecarts_matrice(onc, 0.85)[:2])
chk("la case de la sélection : M16 × 8.8 au départ (90,43 / 60,29), allumée, et chaque case choisit la tige ET la classe",
    re.search(r'<td data-voir="\.brs-f" class="cur" data-sel="([^"]*)"[^>]*><b>90,43</b><small>60,29</small>', o["tableau"])
    and json.loads(html.unescape(re.search(r'class="cur" data-sel="([^"]*)"', o["tableau"]).group(1))) == {"tige": "M16", "classe": "8.8"}
    and 'data-axes="lc"' in o["tableau"])
o20 = M(tige="M20", classe="10.9")
chk("M20 × 10.9 : la case allumée 176,40 / 98,00 ; la fiche « Tige filetée M20 · classe 10.9 » ; la bande F_t,Rd = 176,40 kN",
    bool(re.search(r'class="cur" data-sel="[^"]*"[^>]*><b>176,40</b><small>98,00</small>', o20["tableau"])) and "Tige filetée M20 · classe 10.9" in o20["tableau"]
    and re.sub(r"\s", "", texte(o20["bande"])).startswith("176,40kN"), texte(o20["bande"])[:60])
fiche = re.search(r'<aside class="bbl-f brs-f".*?</aside>', o["tableau"], re.S).group(0)
caps = re.search(r'<div class="brs-caps">(.*?)</div><div class="brs-des">', fiche, re.S)
chk("la fiche : les capacités D'ABORD (avant les dessins), sous l'étiquette « Résistance de calcul à l'ELU » — F_t,Rd 90,43 kN, F_v,Rd 60,29 kN",
    caps and texte(caps.group(1)).startswith("Résistance de calcul à l'ELU") and "90,43" in caps.group(1) and "60,29" in caps.group(1)
    and fiche.index('class="brs-caps"') < fiche.index('class="brs-des"'))
chk("l'applicabilité à un assemblage acier–acier : classe, filet, plan dans le filetage (oui), trous à jeu normal (à vérifier), ancrage dans le béton (hors méthode)",
    re.findall(r'data-etat="(\w+)"', fiche) == ["ok", "ok", "ok", "verifier", "hors"])
chk("les trois dessins (vue de côté, coupe au plan cisaillé, profil du filet) ; la référence ; « Détail du calcul » REPLIÉ",
    all(f'id="{i}"' in fiche for i in ("brs_vue", "brs_coupe", "brs_profil")) and "Tige entièrement filetée M16 (pas gros 2 mm)" in fiche
    and re.search(r'data-repli="brs-detail".*?aria-expanded="false".*?<div class="fo-repli-c" id="fo-repli-brs-detail" hidden>', fiche, re.S))
det = re.search(r'id="fo-repli-brs-detail" hidden>(.*)</div></section>', fiche, re.S).group(1)
chk("le détail : les formules avec leurs valeurs (A_s = π/4 × 14,124² ; 1 × 0,9 × 800 × 157 / 1,25 / 1000), les hypothèses, la référence, les sources",
    "π/4 × 14,124²" in det and "1 × 0,9 × 800 × 157 / 1,25 / 1000" in det and "Hypothèses" in det and "Référence du produit" in det and "Sources" in det
    and "EN 1993-1-8:2005 tableau 3.4" in texte(det), texte(det)[:200])
chk("l'inox : A2-70 · A4-70 · A4-80 « À confirmer », aucune capacité (aucune case)", "A2-70 · A4-70 · A4-80" in o["tableau"] and "À confirmer" in o["tableau"]
    and not re.search(r'data-sel="[^"]*A[24]-', o["tableau"]))


def outil(out) -> str:
    return re.search(r'<section class="bbl-outil" aria-label="Vérifier une tige">.*?</section>', out["tableau"], re.S).group(0)


def ctl(out) -> dict:
    return {k: texte(v) for k, v in re.findall(r'<tr class="[^"]*" data-controle="(\w+)"><th>[^<]*</th><td class="eta">(.*?)</td>', outil(out))}


def verdict(out) -> str:
    return texte(re.search(r'<div class="bbl-vd">(.*?)</div>', outil(out), re.S).group(1))


chk("« Vérifier une tige » : l'outil des boulons, ses mots pour une tige (efforts PAR TIGE, 1 plan dans le filetage), en attente sans effort",
    "Vérifier une tige" in outil(o) and "efforts PAR TIGE" in outil(o) and "1 plan dans le filetage" in outil(o) and verdict(o).startswith("En attente")
    and "par tige" in verdict(o) and 'data-param="Fv"' in outil(o) and 'data-param="Ft"' in outil(o))
RECETTE = [  # (paramètres, η attendus écrits ICI : cisaillement, traction, interaction ; verdict)
    (dict(tige="M16", classe="8.8", Fv="30", Ft="45"), (30 / 60.288, 45 / 90.432, 30 / 60.288 + 45 / (1.4 * 90.432)), "Tige conforme"),
    (dict(tige="M20", classe="8.8", Fv="47,04", Ft="98,784"), (0.5, 0.7, 1.0), "Tige conforme"),
    (dict(tige="M20", classe="8.8", Fv="0", Ft="141,12"), (0.0, 1.0, 1 / 1.4), "Tige conforme"),
    (dict(tige="M20", classe="8.8", Fv="75", Ft="50"), (75 / 94.08, 50 / 141.12, 75 / 94.08 + 50 / (1.4 * 141.12)), "Tige non conforme"),
    (dict(tige="M20", classe="8.8", filetage="non_conforme", Fv="47,04", Ft="98,784"), (47.04 / 79.968, 98.784 / 119.952, 47.04 / 79.968 + 98.784 / (1.4 * 119.952)),
     "Tige non conforme"),
]
ecarts = []
for p, etas, vd in RECETTE:
    x = M(**p)
    lu = ctl(x)
    attendus = {k: f"{e:.3f}".replace(".", ",") for k, e in zip(("cisaillement", "traction", "interaction"), etas)}
    if lu != attendus or not verdict(x).startswith(vd):
        ecarts.append((p, lu, attendus, verdict(x)))
chk("la recette (valeurs écrites ici) : COURANT M16 8.8 30/45 → 0,498 · 0,498 · 0,853 conforme ; LIMITE M20 8.8 47,04/98,784 → interaction 1,000 "
    "conforme ; LIMITE 0/141,12 → traction 1,000 conforme ; DÉPASSEMENT 75/50 → 1,050 non conforme ; non conforme × 0,85 → 1,176 non conforme",
    not ecarts, ecarts[:2])
x = M(tige="M20", classe="8.8", Fv="75", Ft="50")
chk("le dépassement se dit dans la bande (elle reste à l'écran quand la fiche défile) : « non vérifiée (tige) : η = 1,050, interaction »",
    "non vérifiée (tige)" in texte(x["bande"]) and "η = 1,050" in texte(x["bande"]))
chk("un effort illisible : en attente, gardé dans le champ et dit", M(Fv="abc", Ft="10")["message"] and verdict(M(Fv="abc", Ft="10")).startswith("En attente"))

# ============================================================================================ 3. DYWIDAG
print("\n=== 3 · Tige DYWIDAG : la gamme, la charge de service d'abord, le cisaillement à vérifier")
SERVICE_P3 = {"15 FA 0105": 90, "20 FA 0105": 160, "26 FA 0105": 283, "12 FS 0000": 30, "15 FS 0000": 80, "15 VA 0000": 70, "20 FS 0000": 140, "26 ES 0000": 240}
MAX_P3 = {"15 FA 0105": 190, "20 FA 0105": 345, "26 FA 0105": 606, "12 FS 0000": 60, "15 FS 0000": 170, "15 VA 0000": 140, "20 FS 0000": 275, "26 ES 0000": 500}
LIGNE = re.compile(r'<tr[^>]*data-sel="([^"]*)" data-voir="\.brs-f"><th class="nm[^"]*">([^<]*)<span class="brs-sous">(.*?)</span></th>'
                   r'<td class="brs-v"><b>([^<]*)</b></td><td class="brs-av">([^<]*)</td></tr>')
lignes = LIGNE.findall(od["tableau"])
chk("les huit références de la brochure, chacune avec sa charge de service publiée (p. 3) et « à vérifier » au cisaillement ; une ligne choisit la référence",
    len(lignes) == 8 and all(json.loads(html.unescape(s)) == {"article": ref} and v == str(SERVICE_P3[ref]) and c == "à vérifier" for s, ref, _sous, v, c in lignes),
    lignes[:2])
chk("les deux gammes, nommées (DYWIDAG Threadbar type FA, laminée à chaud ; MUKUSOL Threadbar, laminée à froid) ; la nuance sous la référence",
    "DYWIDAG Threadbar <small>type FA, laminée à chaud" in od["tableau"] and "MUKUSOL Threadbar <small>laminée à froid" in od["tableau"]
    and "Ø 15/17 · St 900/1100" in texte(od["tableau"]) and "nuance non publiée" in texte(od["tableau"]))
fd = re.search(r'<aside class="bbl-f brs-f".*?</aside>', od["tableau"], re.S).group(0)
capsd = texte(re.search(r'<div class="brs-caps">(.*?)</div><div class="bib-av">|<div class="brs-caps">(.*?)</div><div class="brs-des">', fd, re.S).group(0))
chk("la fiche (15 FA 0105) : la CHARGE DE SERVICE FABRICANT d'abord (90 kN), puis la CHARGE DE RUPTURE (190 kN, charge maximale publiée), puis "
    "« À vérifier selon le montage »", capsd.index("Charge de service fabricant") < capsd.index("90") < capsd.index("Charge de rupture")
    < capsd.index("190") < capsd.index("À vérifier selon le montage"), capsd[:200])
chk("le recalcul et son écart, dans la fiche : 194,4 kN recalculés (A · f_tk), −2,3 % — « À confirmer » ; A · 900 = 159,04 dans le détail",
    "recalculée 194,4 kN" in texte(fd) and "-2,3 %" in texte(fd) and "À confirmer" in texte(fd) and "159,04" in texte(fd))
f26 = re.search(r'<aside class="bbl-f brs-f".*?</aside>', M(famille="dywidag", article="26 FA 0105")["tableau"], re.S).group(0)
chk("26 FA 0105 : l'accessoire gouverne (250 < 283 kN, p. 7 à 10), dit dans la fiche ; le cône d'escalade 26 E 3038 « Shear Load » 50 (unité à confirmer)",
    "l'accessoire gouverne" in texte(f26) and "250 kN en service" in texte(f26) and "26 E 3038" in texte(f26) and "50" in texte(f26))
chk("chaque référence : sa fiche dit sa charge de service et sa charge maximale publiées",
    all(f"{SERVICE_P3[r]}kN" in texte(M(famille="dywidag", article=r)["bande"]).replace(" ", "").replace("\xa0", "")
        and f"{MAX_P3[r]}" in texte(M(famille="dywidag", article=r)["tableau"]) for r in SERVICE_P3))
fm = texte(M(famille="dywidag", article="15 FS 0000")["tableau"])
chk("MUKUSOL (15 FS 0000) : nuance non publiée — rien ne se recalcule, « À confirmer »", "nuance non publiée" in fm and "ne se recalcule pas" in fm)

# ============================================================================================ 4. le fer à béton
print("\n=== 4 · Fer à béton : N_Rd, N_ser, l'ancrage, le cisaillement selon le montage")
LIGNE_F = re.compile(r'<tr[^>]*data-sel="([^"]*)" data-voir="\.brs-f"><th class="nm[^"]*">(\d+)(?:<small[^>]*>\*</small>)?</th><td>([^<]*)</td>'
                     r'<td class="brs-v"><b>([^<]*)</b></td><td>([^<]*)</td><td class="[^"]*">(.*?)</td></tr>')
lf = LIGNE_F.findall(of["tableau"])


def ecarts_fers(out, fyk: float) -> list:
    """Les lignes du tableau des fers dont N_Rd (A_s · f_yk / 1,15) ou N_ser (A_s · f_yk / 1,5) ne sont pas ceux
    recalculés ici, sur la section nominale π · Ø² / 4."""
    return [(d, nr, ns) for _s, d, _a, nr, ns, _v in LIGNE_F.findall(out["tableau"])
            if nr != fr2(math.pi * int(d) ** 2 / 4 * fyk / 1.15 / 1000) or ns != fr2(math.pi * int(d) ** 2 / 4 * fyk / 1.5 / 1000)]


chk("les douze diamètres (6 à 40), N_Rd = A_s·500/1,15 et N_ser = A_s·500/1,5 recalculés ici ; « à définir » au cisaillement sans montage",
    len(lf) == 12 and not ecarts_fers(of, 500) and all("à définir" in v for *_x, v in lf), (len(lf), ecarts_fers(of, 500)[:2]))
ff = re.search(r'<aside class="bbl-f brs-f".*?</aside>', of["tableau"], re.S).group(0)
cf = texte(re.search(r'<div class="brs-caps">(.*?)</div><div class="brs-des">', ff, re.S).group(1))
chk("la fiche Ø 16 BE 500 S : « Résistance de calcul à l'ELU » N_Rd = 87,42 kN et le cisaillement « À définir selon le montage » ; "
    "« ELS / méthode Bureau » N_ser = 67,02 kN ; l'hypothèse d'ancrage l_bd = 580 mm (572 calculés, C30/37)",
    cf.index("Résistance de calcul à l'ELU") < cf.index("87,42") < cf.index("À définir selon le montage") < cf.index("ELS / méthode Bureau")
    < cf.index("67,02") < cf.index("580") and "572 mm calculés" in cf and "C30/37" in cf, cf[:300])
lien = re.search(r'href="(bibliotheque-beton\?[^"]*)"', ff).group(1)
chk("le lien vers Béton › Ancrages porte le même Ø, la classe et la nuance (« rubrique=ancrages&classe=C30%2F37&fyk=500&conditions=bonnes&phi=16 »)",
    html.unescape(lien) == "bibliotheque-beton?rubrique=ancrages&classe=C30%2F37&fyk=500&conditions=bonnes&phi=16", lien)
f28 = re.search(r'<aside class="bbl-f brs-f".*?</aside>', M(famille="fer", phi="28")["tableau"], re.S).group(0)
# l_bd de Ø 28 en C30/37, bonnes conditions, écrit ICI : f_ctk,0,05 = 0,7 · 0,30 · f_ck^(2/3) (EN 1992-1-1 tableau 3.1),
# f_ctd = α_ct · f_ctk,0,05 / γ_c avec α_ct = 1 (§3.1.6(2)), f_bd = 2,25 · η1 · η2 · f_ctd (8.2), l_b,rqd = (Ø/4) · (σ_sd /
# f_bd) avec σ_sd = f_yd (8.3), α1 … α5 = 1 (barre droite) ; retenue au cm supérieur
LBD_28 = 28 / 4 * (500 / 1.15) / (2.25 * 1.0 * 0.7 * 0.30 * 30 ** (2 / 3) / 1.5)
f28_plat = re.sub(r"[\s \xa0]", "", texte(f28))
chk(f"Ø 28 (pas une ligne du tableau des ancrages) : le lien n'impose pas de Ø et le dit ; l_bd vient du même moteur ({LBD_28:.1f} → 1 010 mm)",
    "phi=" not in re.search(r'href="(bibliotheque-beton\?[^"]*)"', f28).group(1) and "n'est pas une ligne de ce tableau" in texte(f28)
    and math.ceil(LBD_28 / 10) * 10 == 1010 and "lbd=1010mm" in f28_plat and f"({round(LBD_28):d}mmcalculés)" in f28_plat,
    f28_plat[:400])
oj = M(famille="fer", cas="joint", surface="rugueuse", alpha="90")
fj = texte(re.search(r'<aside class="bbl-f brs-f".*?</aside>', oj["tableau"], re.S).group(0))
V_JOINT = math.pi * 16 ** 2 / 4 * 500 / 1.15 * (0.7 * math.sin(math.pi / 2) + math.cos(math.pi / 2)) / 1000  # éq. (6.25), écrit ici
cartes_j = texte(re.search(r'<div class="brs-caps">(.*?)</div><div class="brs-des">', oj["tableau"], re.S).group(1))
chk(f"joint de reprise rugueux, α = 90° : V_Rd,s = A_s · f_yd · (0,7 · sin 90° + cos 90°) = {fr2(V_JOINT)} kN, sous l'ÉLU (dans sa carte) ; la colonne "
    "du tableau suit ; le rappel de l'éq. (6.25) (c · f_ctd, μ · σ_n, 0,5 · ν · f_cd)",
    fr2(V_JOINT) == "61,19" and cartes_j.index("Résistance de calcul à l'ELU") < cartes_j.index("61,19") < cartes_j.index("ELS / méthode Bureau")
    and "0,5 · ν · fcd" in fj and "c · fctd" in fj and "μ · σn" in fj and f"<b>{fr2(V_JOINT)}</b>" in oj["tableau"], cartes_j[:300])
ojk = M(famille="fer", cas="joint", surface="indentee", alpha="45")
chk("joint à clés, α = 45° : 201,06 × 434,78 × (0,9 × sin 45° + cos 45°) = 117,29 kN",
    fr2(math.pi * 64 * 500 / 1.15 * (0.9 * math.sin(math.pi / 4) + math.cos(math.pi / 4)) / 1000) in texte(ojk["tableau"]))
og = M(famille="fer", cas="goujon")
chk("goujon : « À confirmer », aucune valeur, la raison dite (aucune méthode citable)", "À confirmer" in texte(og["tableau"])
    and "aucune méthode dans les normes applicables en Belgique" in texte(og["tableau"]) and "à confirmer" in texte(og["tableau"]))


# (relecture du 02/12/2026) le cisaillement : AUCUN cas par défaut, une capacité seulement pour un cas DÉFINI
def entete_cis(out) -> str:
    """L'en-tête de la colonne du cisaillement, ses deux rangs séparés d'une espace (« Cisaillement kN · à définir »)."""
    return texte(re.search(r'<th rowspan="2" title="Cisaillement[^"]*">(.*?)</th>', out["tableau"]).group(1).replace("</span><span", "</span> <span"))


def valeurs_cis(out) -> list:
    """Les cases de la colonne du cisaillement qui portent une VALEUR (en gras), sur toutes les lignes."""
    return [v for *_x, v in LIGNE_F.findall(out["tableau"]) if v.startswith("<b>")]


def sans_valeur_cis(out) -> bool:
    """Aucune capacité au cisaillement nulle part : ni dans la colonne, ni dans la fiche (carte, outil, détail, bande)."""
    return not valeurs_cis(out) and "V<sub>Rd,s</sub>" not in out["tableau"] and "V_Rd,s" not in json.dumps(out["fiche"], ensure_ascii=False) \
        and "cisaillement : " in texte(out["bande"]) and not re.search(r"cisaillement : \d", texte(out["bande"]))


cd_ = texte(re.search(r'<div class="brs-caps">(.*?)</div><div class="brs-des">', ff, re.S).group(1))
chk("PAR DÉFAUT, aucun cas de cisaillement : la colonne « Cisaillement · kN · à définir », « à définir » sur les douze lignes, aucune valeur "
    "(colonne, fiche, bande) ; la fiche dit « À définir selon le montage » et les DEUX méthodes (joint de reprise §6.2.5 éq. 6.25 ; goujon À confirmer), "
    "et le rappel c · f_ctd + μ · σ_n ≤ 0,5 · ν · f_cd",
    of["params"]["cas"] == "a_definir" and of["params"]["surface"] == "" and entete_cis(of) == "Cisaillement kN · à définir" and sans_valeur_cis(of)
    and "À définir selon le montage" in cd_ and "deux montages : joint de reprise — EN 1992-1-1 §6.2.5, éq. (6.25)" in cd_ and "goujon — À confirmer" in cd_
    and "c · fctd + μ · σn" in texte(ff) and "0,5 · ν · fcd" in texte(ff), (entete_cis(of), valeurs_cis(of)[:2], cd_[:240]))
oj0 = M(famille="fer", cas="joint")
fj0 = re.search(r'<aside class="bbl-f brs-f".*?</aside>', oj0["tableau"], re.S).group(0)
chk("joint de reprise CHOISI sans surface : aucune n'est supposée — la colonne « joint, surface à choisir », aucune valeur ; la fiche « À définir "
    "selon le montage », « choisir la surface » en tête du menu (très lisse, lisse, rugueuse, à clés, dans cet ordre), α = 90° proposé",
    entete_cis(oj0) == "Cisaillement kN · joint, surface à choisir" and sans_valeur_cis(oj0) and "aucune n'est supposée" in texte(fj0)
    and re.findall(r'<select data-param="surface"><option value="([^"]*)"', fj0) == [""]
    and re.findall(r'<option value="(\w*)"', re.search(r'<select data-param="surface">.*?</select>', fj0).group(0)) == ["", "tres_lisse", "lisse", "rugueuse", "indentee"]
    and re.search(r'data-param="alpha"[^>]*value="90"|value="90"[^>]*data-param="alpha"', fj0) is not None and oj0["message"] is None,
    (entete_cis(oj0), valeurs_cis(oj0)[:2], texte(fj0)[:200]))
chk("une fois la surface choisie, la colonne s'intitule avec le cas (« joint, surface rugueuse, α 90° ») et porte la part de chaque barre",
    entete_cis(oj) == "Cisaillement kN · joint, surface rugueuse, α 90°" and len(valeurs_cis(oj)) == 12
    and "cisaillement : 61,19" in texte(oj["bande"]).replace("\xa0", " "), (entete_cis(oj), texte(oj["bande"])[-120:]))
oa = M(famille="fer", phi="20", cas="joint", surface="indentee", alpha="60")
chk("une adresse qui porte le cas le garde : Ø 20, joint à clés, α = 60° → 174,76 kN (recalculés ici) ; la colonne « joint, surface à clés, α 60° »",
    fr2(math.pi * 400 / 4 * 500 / 1.15 * (0.9 * math.sin(math.pi / 3) + math.cos(math.pi / 3)) / 1000) == "174,76" and "<b>174,76</b>" in oa["tableau"]
    and entete_cis(oa) == "Cisaillement kN · joint, surface à clés, α 60°" and oa["params"]["surface"] == "indentee", entete_cis(oa))
chk("une surface inconnue dans l'adresse : ignorée et dite — aucune n'est supposée à sa place",
    M(famille="fer", cas="joint", surface="beton_brut")["params"]["surface"] == "" and M(famille="fer", cas="joint", surface="beton_brut")["message"] is not None
    and sans_valeur_cis(M(famille="fer", cas="joint", surface="beton_brut")))
o4 = M(famille="fer", nuance="B400")
chk("B400 : f_yk = 400 — les douze lignes recalculées ici (Ø 16 : N_Rd = 69,93 kN, N_ser = 53,62 kN) ; sa désignation belge « À confirmer »",
    not ecarts_fers(o4, 400) and len(LIGNE_F.findall(o4["tableau"])) == 12 and "<b>69,93</b>" in o4["tableau"] and "53,62" in o4["tableau"]
    and "désignation belge n'est pas sourcée — À confirmer" in texte(o4["tableau"]), ecarts_fers(o4, 400)[:2])
chk("Ø 6 et Ø 30 marqués hors de la gamme BE 500 S de Riva ; la fiche de Ø 30 le dit",
    len(re.findall(r'<small title="hors de la gamme BE 500 S', of["tableau"])) == 2 and "hors de la gamme BE 500 S" in texte(M(famille="fer", phi="30")["tableau"]))

# ============================================================================================ 5. les étiquettes
print("\n=== 5 · Les étiquettes ne se mélangent jamais")
ETIQ = ("Résistance de calcul à l'ELU", "Charge de service fabricant", "ELS / méthode Bureau", "Charge de rupture")


def etiquettes(out) -> set:
    f_ = re.search(r'<aside class="bbl-f brs-f".*?</aside>', out["tableau"], re.S).group(0)
    return set(re.findall(r'<h4 class="brs-cap-t">([^<]*)</h4>', f_)) & set(ETIQ)


chk("tige : la seule étiquette « Résistance de calcul à l'ELU » ; DYWIDAG : « Charge de service fabricant » et « Charge de rupture » (aucune ELU) ; "
    "fer : « Résistance de calcul à l'ELU » et « ELS / méthode Bureau » (aucune charge de service, aucune rupture)",
    etiquettes(o) == {ETIQ[0]} and etiquettes(od) == {ETIQ[1], ETIQ[3]} and etiquettes(of) == {ETIQ[0], ETIQ[2]},
    (etiquettes(o), etiquettes(od), etiquettes(of)))
chk("aucune conversion : N_ser n'est pas N_Rd × 1,15 / 1,5 écrit comme une ELU, la charge de service DYWIDAG n'a aucune ELU déduite",
    "Résistance de calcul" not in texte(od["tableau"]) and "ELU" not in re.sub(r"aucune résistance de calcul à l'ELU|pas de conversion ELS ↔ ELU", "", texte(od["pourquoi"])))

# ============================================================================================ 6. la recherche
print("\n=== 6 · La recherche : diamètre, classe ou nuance, référence")


def lignes_tige(out):
    return re.findall(r'<tr(?: class="on")?><th class="nm">(M\d+)<small>', out["tableau"])


def classes_tige(out):
    return re.findall(r'<th class="k" title="classe ([\d.]+)', out["tableau"])


chk("« M20 » : la seule ligne M20, les sept classes ; la sélection suit (M20 × 8.8)", lignes_tige(M(recherche="M20")) == ["M20"]
    and len(classes_tige(M(recherche="M20"))) == 7 and M(recherche="M20")["params"]["tige"] == "M20")
chk("« 8.8 » : la seule colonne 8.8, les treize tiges ; « 10.9 M24 » : une case, choisie", classes_tige(M(recherche="8.8")) == ["8.8"]
    and len(lignes_tige(M(recherche="8.8"))) == 13 and M(recherche="10.9 M24")["params"]["tige"] == "M24" and M(recherche="10.9 M24")["params"]["classe"] == "10.9")
o20fa = M(recherche="20 FA")
chk("« 20 FA » cherché dans les tiges : rien, et la famille où il trouve (« Tige DYWIDAG · 1 ») et « Effacer la recherche »",
    "Aucune tige ne répond" in texte(o20fa["tableau"]) and "Tige DYWIDAG · 1" in texte(o20fa["tableau"]) and "Effacer la recherche" in texte(o20fa["tableau"])
    and '"famille": "dywidag"' in html.unescape(o20fa["tableau"]))
chk("« 20 FA » dans DYWIDAG : la seule 20 FA 0105, choisie ; « 26,5 » : les deux 26,5 ; « mukusol » : les cinq ; « inox » : la 15 VA",
    [x[1] for x in LIGNE.findall(M(famille="dywidag", recherche="20 FA")["tableau"])] == ["20 FA 0105"]
    and M(famille="dywidag", recherche="20 FA")["params"]["article"] == "20 FA 0105"
    and [x[1] for x in LIGNE.findall(M(famille="dywidag", recherche="26,5")["tableau"])] == ["26 FA 0105", "26 ES 0000"]
    and len(LIGNE.findall(M(famille="dywidag", recherche="mukusol")["tableau"])) == 5
    and [x[1] for x in LIGNE.findall(M(famille="dywidag", recherche="inox")["tableau"])] == ["15 VA 0000"])
chk("« BE 500 », « ha16 », « Ø16 » dans les fers : la nuance, puis la seule ligne Ø 16",
    len(LIGNE_F.findall(M(famille="fer", recherche="BE 500")["tableau"])) == 12
    and [x[1] for x in LIGNE_F.findall(M(famille="fer", recherche="ha16")["tableau"])] == ["16"]
    and [x[1] for x in LIGNE_F.findall(M(famille="fer", recherche="Ø16")["tableau"])] == ["16"])
ob = M(famille="fer", recherche="B400")
chk("« B400 » alors que BE 500 S est ouverte : rien, et « Fer à béton · B400 · 12 » le propose", "Fer à béton · B400 · 12" in texte(ob["tableau"])
    and '"nuance": "B400"' in html.unescape(ob["tableau"]))
chk("« a4-70 » : la ligne de l'inox s'allume (« À confirmer »), aucune case", 'class="brs-inox on"' in M(recherche="a4-70")["tableau"]
    and not CASE.findall(M(recherche="a4-70")["tableau"]))
op = M(recherche=PIEGE)
chk("une recherche piégée est échappée partout (barre, tableau, adresse)", PIEGE not in op["barre"] and PIEGE not in op["tableau"]
    and html.escape(PIEGE) in op["tableau"] and op["params"]["recherche"] == PIEGE)


# ============================================================================================ 7. les dessins
print("\n=== 7 · Les dessins : textes dans leur dessin, aucun sur un autre, les efforts, les cotes")


def boites_textes(svg: str) -> list:
    """Les textes d'un dessin et leurs boîtes, estimées À PART du module des dessins (la règle de
    tests/test_api_web_bibliotheque_boulons.py) : 0,55 corps par caractère, 0,95 au-dessus de la ligne de base, 0,25
    dessous."""
    out = []
    for attrs, contenu in re.findall(r"<text ([^>]*)>(.*?)</text>", svg):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', attrs))
        x, y, fs = float(a["x"]), float(a["y"]), float(a["font-size"])
        t = html.unescape(re.sub(r"<[^>]+>", "", contenu))
        w = 0.55 * fs * len(t)
        g0, g1 = {"start": (0.0, w), "middle": (-w / 2, w / 2), "end": (-w, 0.0)}[a["text-anchor"]]
        out.append((t, (x - 0.95 * fs, y - g1, x + 0.25 * fs, y - g0) if "rotate(" in a.get("transform", "")
                    else (x + g0, y - 0.95 * fs, x + g1, y + 0.25 * fs)))
    return out


def textes_hors(svg: str) -> list:
    vx, vy, vw, vh = map(float, re.search(r'viewBox="([^"]+)"', svg).group(1).split())
    return [t for t, b in boites_textes(svg) if b[0] < vx or b[1] < vy or b[2] > vx + vw or b[3] > vy + vh]


def textes_superposes(svg: str) -> list:
    b = boites_textes(svg)
    return [(t1, t2) for i, (t1, a) in enumerate(b) for t2, c in b[i + 1:]
            if min(a[2], c[2]) - max(a[0], c[0]) > 0.3 and min(a[3], c[3]) - max(a[1], c[1]) > 0.3]


def dessins():
    for d in TF.DIAMETRES:
        g = TF.geometrie(d)
        for grand in (False, True):
            yield f"M{d} vue{' grand' if grand else ''}", DB.vue_tige("v", g, grand)
            yield f"M{d} coupe{' grand' if grand else ''}", DB.coupe_tige("c", g, grand)
            yield f"M{d} profil{' grand' if grand else ''}", DB.profil_filet("p", g, grand)
    for b in DY.gamme():
        for grand in (False, True):
            yield f"{b['reference']} vue{' grand' if grand else ''}", DB.vue_dywidag("v", b, grand)
            yield f"{b['reference']} coupe{' grand' if grand else ''}", DB.coupe_dywidag("c", b, grand)
    for d in FE.DIAMETRES:
        for cas, alpha in (("a_definir", 90.0), ("joint", 90.0), ("joint", 60.0), ("joint", 45.0), ("goujon", 90.0)):
            yield f"Ø{d} {cas} {alpha:g}", DB.vue_fer("v", d, cas, alpha)
        yield f"Ø{d} coupe", DB.coupe_fer("c", d)


TOUS = list(dessins())
hors = [(n, h) for n, s in TOUS for h in textes_hors(s)]
chk(f"chaque texte tient dans la viewBox de son dessin ({len(TOUS)} dessins : 13 tiges × 3 vues, 8 références × 2, 12 fers × 6 ; fiche et « Agrandir »)",
    not hors, hors[:4])
sup = [(n, x) for n, s in TOUS for x in textes_superposes(s)]
chk("aucun texte n'en recouvre un autre (mêmes dessins)", not sup, sup[:4])
EFFORT = DB.EFFORT


def efforts(svg: str) -> tuple:
    """(flèches pleines d'effort, dans la couleur des efforts ; flèches en tirets « à vérifier », en gris) — une pointe
    dont la couleur ne dit pas sa nature n'est comptée nulle part."""
    pointes = re.findall(r'<path d="M[^"]*Z" fill="([^"]*)" data-effort="(\w+)"/>', svg)
    return (pointes.count((EFFORT, "plein")), pointes.count((DB.A_VERIFIER, "tirets")))


vt, vd_, vf, vj = DB.vue_tige("v", TF.geometrie(16)), DB.vue_dywidag("v", DY.barre("15 FA 0105")), DB.vue_fer("v", 16), DB.vue_fer("v", 16, "joint", 60.0)
chk("les EFFORTS dessinés : la traction aux deux bouts et le cisaillement de part et d'autre du plan (tige : 4 flèches pleines, « traction », "
    "« cisaillement ») ; DYWIDAG : la traction pleine, le cisaillement en tirets « à vérifier » ; fer : à définir en tirets, le joint en plein",
    efforts(vt) == (4, 0) and "traction" in texte(vt) and "cisaillement" in texte(vt) and "plan de cisaillement" in texte(vt)
    and efforts(vd_) == (2, 2) and "à vérifier" in texte(vd_) and efforts(vf) == (2, 2) and efforts(vj) == (4, 0) and "joint" in texte(vj) and "α = 60°" in texte(vj),
    (efforts(vt), efforts(vd_), efforts(vf), efforts(vj)))
ct, pt = DB.coupe_tige("c", TF.geometrie(16)), DB.profil_filet("p", TF.geometrie(16))
chk("les cotes de la tige M16 : P = 2 et d = 16 (vue) ; d, d₂ = 14,7, d_s = 14,12, d₃ = 13,55 et A_s = 157 mm² (coupe) ; 60°, P, d₂, d₃ (profil)",
    "P = 2" in texte(vt) and "d = 16" in texte(vt) and all(x in texte(ct) for x in ("d = 16", "d2 = 14,7", "ds = 14,12", "d3 = 13,55", "As = 157 mm²"))
    and all(x in texte(pt) for x in ("60°", "P = 2", "d2 = 14,7", "d3 = 13,55")), (texte(vt), texte(ct), texte(pt)))
chk("DYWIDAG : « pas : non publié », Ø nominal et Ø sur filets (vue et coupe) ; fer : le Ø nominal sur la coupe",
    "pas : non publié" in texte(vd_) and "Ø nominal 15" in texte(vd_) and "Ø sur filets 17" in texte(vd_)
    and "Ø 17" in texte(DB.coupe_dywidag("c", DY.barre("15 FA 0105"))) and "Ø 15 nominal" in texte(DB.coupe_dywidag("c", DY.barre("15 FA 0105")))
    and "Ø 16 nominal" in texte(DB.coupe_fer("c", 16)))
chk("le profil du filet à ses cotes : crête P/8, flancs à 60° (sommet du creux à 7H/8), fond P/6 sur d₃ — la silhouette d'un pas recalculée ici",
    DB._dents(0, 2.0, 2.0, 0.0, 0.0, 1.0)[:4] == [(0, 0.0), (0.125, 0.0), (0.8333333333333334, 1.0), (1.1666666666666667, 1.0)], DB._dents(0, 2.0, 2.0, 0.0, 0.0, 1.0)[:4])

# ============================================================================================ 8. mutations
print("\n=== 8 · Mutations : chacune fait rougir son contrôle")


class Abime:
    def __init__(self, mod, **attrs):
        self.mod, self.attrs, self.avant = mod, attrs, {}

    def __enter__(self):
        for k, v in self.attrs.items():
            self.avant[k] = getattr(self.mod, k)
            setattr(self.mod, k, v)

    def __exit__(self, *_):
        for k, v in self.avant.items():
            setattr(self.mod, k, v)


with Abime(BR, SERVICE=BR.ELU):
    chk("mutation « la charge de service DYWIDAG étiquetée ELU » : le contrôle des étiquettes rougit", etiquettes(M(famille="dywidag")) != {ETIQ[1], ETIQ[3]})
with Abime(TF, K_TAILLE_NON_CONFORME=1.0, FILETAGES={**TF.FILETAGES, "non_conforme": (TF.FILETAGES["non_conforme"][0], 1.0, TF.FILETAGES["non_conforme"][2])}):
    chk("mutation « le filet non conforme sans 0,85 » : la matrice ne vaut plus 0,85 × la matrice roulée", bool(ecarts_matrice(M(filetage="non_conforme"), 0.85)))
with Abime(BR, SUJET_TIGE=None):
    chk("mutation « l'outil des boulons sans les mots d'une tige » : « Vérifier une tige » disparaît", "Vérifier une tige" not in M()["tableau"])
_jet = BR.jetons
with Abime(BR, jetons=lambda r: [j for j in _jet(r) if not re.fullmatch(r"m?\d+", j)]):
    chk("mutation « la recherche ne lit plus les diamètres » : « M20 » montre les treize tiges", lignes_tige(M(recherche="M20")) != ["M20"])
with Abime(DBB._Emprise, texte=lambda self, *a, **k: None):
    chk("mutation « les textes hors de l'emprise » : des textes sortent de leur dessin", any(textes_hors(s) for _n, s in list(dessins())[:12]))
with Abime(FE, GAMMA_S_BUREAU=1.15):
    chk("mutation « la méthode du bureau prend le γ_s de l'ELU » : le recalcul de N_ser (A_s·500/1,5) rougit", bool(ecarts_fers(M(famille="fer"), 500)))
with Abime(FE, GAMMA_S=1.0):
    chk("mutation « N_Rd sans γ_s » : le recalcul de N_Rd (A_s·500/1,15) rougit", bool(ecarts_fers(M(famille="fer"), 500)))
with Abime(DY, BARRES=tuple(b[:6] + (b[6] + 1,) + b[7:] if b[0] == "20 FA 0105" else b for b in DY.BARRES)):
    chk("mutation « une charge de service DYWIDAG recopiée de travers (161 kN) » : la relecture de la brochure rougit",
        any(v != str(SERVICE_P3[ref]) for _s, ref, _sous, v, _c in LIGNE.findall(M(famille="dywidag")["tableau"])))
with Abime(FE, CAS_DEFAUT="joint"), Abime(IF, SURFACE_DEFAUT="indentee"):
    chk("mutation « le cas le plus favorable par défaut (joint à clés) » : le fer s'ouvre avec une capacité au cisaillement — le contrôle « par défaut » rougit",
        not sans_valeur_cis(M(famille="fer")) and entete_cis(M(famille="fer")) != "Cisaillement kN · à définir")
with Abime(IF, SURFACE_DEFAUT="rugueuse"):
    chk("mutation « une surface supposée » : un joint choisi sans surface porte déjà une valeur — le contrôle « sans surface » rougit",
        not sans_valeur_cis(M(famille="fer", cas="joint")))
_cis = FE.cisaillement
with Abime(FE, cisaillement=lambda cas, d, n, surface=None, alpha=90.0: _cis(cas, d, n, surface or "tres_lisse", alpha)):
    chk("mutation « le moteur prend une surface quand il n'en reçoit pas » (même la moins favorable) : le contrôle « sans surface » rougit",
        not sans_valeur_cis(M(famille="fer", cas="joint")))
chk("après les mutations, la rubrique est revenue (M16 8.8 : 90,43 ; DYWIDAG : charge de service d'abord ; fer : aucun cas par défaut)",
    "<b>90,43</b><small>60,29</small>" in M()["tableau"] and etiquettes(M(famille="dywidag")) == {ETIQ[1], ETIQ[3]} and sans_valeur_cis(M(famille="fer")))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
