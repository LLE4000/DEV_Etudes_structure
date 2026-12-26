# -*- coding: utf-8 -*-
"""La rubrique « BARRES » — « Résistance des barres » — de la Bibliothèque Acier (api_web/biblio_barres.py, ses dessins
api_web/dessin_biblio_barre.py ; docs/site/BIBLIOTHEQUES.md § 2.3, révisions du 01/12/2026 et du 02/12/2026), vérifiée
en Python ordinaire. La suite sœur de tests/test_barres_resistance_moteur.py (les moteurs).

1. La rubrique : le menu (« Tiges, coffrage, fers »), le titre, les trois familles (« Tige filetée · Tige de coffrage ·
   Fer à béton HA »), la barre (famille, recherche, et le seul choix qui change le calcul : le filetage d'une tige, la
   nuance d'un fer), ni bande ni sources au bas de la page, la fiche figée relue strictement (api_web/fiches.relire).
2. La FICHE, dans l'ordre demandé : la désignation (et la référence commerciale), un ou deux résultats avec leur
   libellé complet, l'hypothèse dessous, UN croquis compact et UNE commande d'agrandissement, l'outil, « Comparer les
   valeurs » et « Références et hypothèses » REPLIÉS (ce dernier en bas) ; aucun chemin de fichier.
3. Tige filetée : la matrice 13 × 7 — CHAQUE case recalculée ici —, la fiche (90,43 / 60,29 kN, A_s au plan cisaillé, sans
   bras de levier), « Vérifier mes efforts » : un cas courant, deux à la limite, un dépassement, un champ incomplet, un
   changement de barre après saisie (le verdict suit la NOUVELLE barre) ; « Comparer » : ELU et admissible Bureau
   (F_Rd / 1,5), l'effort de chacune ; le volet : les valeurs caractéristiques, « pas un seuil ».
4. Tige de coffrage : les huit références (DYWIDAG FA, MUKUSOL) et leur charge admissible relue dans la brochure ; la
   fiche : « Charge admissible fabricant », aucun cisaillement, « Max Load » sous son libellé d'origine dans le volet, les
   liens de la brochure et du produit, l'accessoire qui gouverne.
5. Fer à béton HA : la section et la traction ELU recalculées, « Sous réserve d'un ancrage suffisant », « Vérifier
   l'ancrage » (le Ø choisi), « Comparer » : ELU et admissible Bureau (f_yk / 1,5) ; ni formulaire d'ancrage ni joint.
6. Les BASES ne se mélangent jamais.
7. La recherche — et une recherche SANS RÉSULTAT efface la fiche.
8. Les dessins : textes dans leur dessin, aucun sur un autre, les efforts (aucun cisaillement hors de la tige filetée),
   les seules cotes sourcées.
9. Mutations : chacune fait rougir son contrôle.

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
from api_web import commun as C  # noqa: E402
from api_web import dessin_biblio_barre as DB  # noqa: E402
from api_web import dessin_biblio_boulon as DBB  # noqa: E402
from api_web import fiches as FI  # noqa: E402
from api_web.icones import ICONES  # noqa: E402
from beton.bibliotheque import fers as FE  # noqa: E402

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


def fiche(out) -> str:
    m = re.search(r'<aside class="bbl-f brs-f[^"]*".*?</aside>', out["tableau"], re.S)
    return m.group(0) if m else ""


def valeurs(out) -> list:
    """Les résultats de la fiche : [(libellé, symbole, valeur, unité)]."""
    return [(texte(lib), texte(sym), v, texte(u)) for lib, sym, v, u in
            re.findall(r'<div class="brs-val [^"]*"><dt><span>(.*?)</span>(.*?)</dt><dd><b>([^<]*)</b>(.*?)</dd></div>', fiche(out))]


def conditions(out) -> str:
    m = re.search(r'<ul class="brs-cond">(.*?)</ul>', fiche(out), re.S)
    return texte(m.group(1)) if m else ""


def repli(out, cle: str) -> str:
    """Le contenu d'un volet replié de la fiche — et None s'il n'est pas FERMÉ (aria-expanded false, contenu hidden)."""
    m = re.search(rf'<section class="fo-repli" data-repli="{cle}"><h3><button[^>]*aria-expanded="false"[^>]*>.*?</button></h3>'
                  rf'<div class="fo-repli-c" id="fo-repli-{cle}" hidden>(.*?)</div></section>', fiche(out), re.S)
    return m.group(1) if m else None


def comparer(out) -> list:
    """« Comparer les valeurs » : [(base, effort à comparer, [valeurs])]."""
    c = repli(out, "brs-comparer") or ""
    return [(texte(b), texte(e), re.findall(r"<td><b>([^<]*)</b></td>", tds)) for b, e, tds in
            re.findall(r'<tr class="brs-\w+"><th scope="row">(.*?)<small>(.*?)</small></th>(.*?)</tr>', c)]


def dessins_de(h: str) -> list:
    """Les DESSINS d'un morceau d'écran (les icônes, <svg class="i">, n'en sont pas)."""
    return re.findall(r'<svg id="([^"]+)" class="bbl-svg"', h)


PIEGE = '<img src=x onerror=alert(1)>'
GAMMA_M2 = 1.25
o, od, of = M(), M(famille="dywidag"), M(famille="fer")

# ============================================================================================ 1. la rubrique
print("=== 1 · La rubrique : menu, titre, familles, barre, fiche figée")
chk("le menu : la quatrième entrée « Barres », sous-titre « Tiges, coffrage, fers », le pictogramme de la tige filetée",
    re.findall(r'data-rubrique="([^"]+)"', B.menu())[-1] == "barres" and ICONES["tige-filetee"] in B.menu()
    and "Tiges, coffrage, fers" in B.menu() and B.RUBRIQUES[-1] == ("barres", "Barres", "Tiges, coffrage, fers", "tige-filetee"))
chk("le titre de la page : « Résistance des barres » ; la rubrique et la bibliothèque dites", o["titre"] == "Résistance des barres"
    and o["rubrique"] == "barres" and o["bibliotheque"] == "acier" and o["message"] is None)
SEG_FAMILLE = re.compile(r'<div class="seg" data-param="famille">(.*?)</div>')
chk("la barre : « Tige filetée | Tige de coffrage | Fer à béton HA » (Tige filetée au départ), la recherche, le filetage (tige)",
    SEG_FAMILLE.search(o["barre"]) and re.findall(r"<button[^>]*>([^<]*)</button>", SEG_FAMILLE.search(o["barre"]).group(1))
    == ["Tige filetée", "Tige de coffrage", "Fer à béton HA"]
    and 'class="on" data-valeur="tige"' in o["barre"] and 'data-param="recherche"' in o["barre"] and 'data-param="filetage"' in o["barre"]
    and 'data-param="nuance"' not in o["barre"], o["barre"][:300])
chk("la barre ne garde que le choix qui change le calcul de la famille : la nuance d'un fer, rien de plus pour le coffrage",
    'data-param="nuance"' in of["barre"] and 'data-param="filetage"' not in of["barre"]
    and 'data-param="nuance"' not in od["barre"] and 'data-param="filetage"' not in od["barre"])
chk("chaque paramètre de la barre est relu (data-param ↔ params), pour les trois familles",
    all(set(re.findall(r'data-param="([^"]+)"', x["barre"])) <= set(x["params"]) for x in (o, of, od)))
chk("les paramètres des TROIS familles restent dans l'adresse (on passe de l'une à l'autre sans perdre sa ligne) — et plus ceux de "
    "l'ancien outil du fer (montage, surface, angle, béton, adhérence)",
    all(set(x["params"]) == {"famille", "tige", "classe", "filetage", "Fv", "Ft", "article", "phi", "nuance", "recherche"} for x in (o, of, od)),
    sorted(o["params"]))
ancienne = M(famille="fer", cas="joint", surface="rugueuse", alpha="60", beton="C30/37", adherence="bonnes")
chk("une adresse ancienne (montage, surface, angle…) s'ouvre sans erreur : les paramètres de l'outil retiré se perdent en silence",
    ancienne["message"] is None and "cas" not in ancienne["params"] and fiche(ancienne) and "brs-f-vide" not in fiche(ancienne))
chk("ni bande ni sources au bas de la page : la fiche porte la valeur, et ses documents dans « Références et hypothèses »",
    all(x["bande"] == "" and x["sources"] == "" for x in (o, od, of, M(Fv="30", Ft="45"))))
relues = []
for x in (o, of, od, M(famille="fer", nuance="B400"), M(Fv="40", Ft="60")):
    try:
        FI.relire(x["fiche"])
        relues.append(True)
    except ValueError as e:
        relues.append(str(e))
chk("la fiche figée de chaque famille se relit strictement (api_web/fiches.relire) et porte le moteur de la bibliothèque",
    all(r is True for r in relues) and o["fiche"]["moteur"] == f"{B.TITRE} {B.VERSION}", relues)
chk("une adresse abîmée : chaque paramètre illisible reprend son défaut, et le message le dit",
    M(famille="zzz", tige="M99", classe="9.9", article="99 XX", phi="17")["message"] is not None and M(famille="zzz")["params"]["famille"] == "tige")
chk("« m20 », « 20 », « M 20 » ouvrent la tige M20", all(M(tige=v)["params"]["tige"] == "M20" for v in ("m20", "20", "M 20", 20)))
ex = re.search(r'data-param="recherche"[^>]*placeholder="([^"]*)" data-court="([^"]*)"', o["barre"])
chk("le texte d'exemple de la recherche : entier au PC (« M20 · 8.8 · 20 FA · BE 500 · Ø16 ») ; sa forme courte pour le téléphone, une "
    "barre de chaque famille, 17 caractères au plus (« M20 · 20 FA · Ø16 »)",
    ex is not None and ex.group(1) == BR.EXEMPLE_RECHERCHE == "M20 · 8.8 · 20 FA · BE 500 · Ø16" and ex.group(2) == "M20 · 20 FA · Ø16"
    and len(ex.group(2)) <= 17, ex.groups() if ex else o["barre"][:200])

# ============================================================================================ 2. la fiche
print("\n=== 2 · La fiche : l'ordre, un croquis, une commande d'agrandissement, les volets repliés")


def ordre(out) -> list:
    """Les morceaux de la fiche, dans l'ordre où ils viennent."""
    f = fiche(out)
    reperes = (("designation", 'class="brs-nom"'), ("reference", 'class="brs-ref"'), ("resultats", 'class="brs-vals"'), ("hypothese", 'class="brs-cond"'),
               ("croquis", 'class="brs-fig brs-croquis"'), ("outil", 'class="bbl-outil"'), ("comparer", 'data-repli="brs-comparer"'),
               ("references", 'data-repli="brs-references"'))
    pos = [(f.find(r), n) for n, r in reperes if f.find(r) >= 0]
    return [n for _p, n in sorted(pos)]


chk("tige : désignation, référence, résultats, hypothèse, croquis, outil, « Comparer », « Références et hypothèses » — dans cet ordre",
    ordre(o) == ["designation", "reference", "resultats", "hypothese", "croquis", "outil", "comparer", "references"], ordre(o))
chk("coffrage : désignation, référence, résultat, hypothèse, croquis, « Références et hypothèses » (ni outil ni comparatif : aucune valeur Bureau)",
    ordre(od) == ["designation", "reference", "resultats", "hypothese", "croquis", "references"], ordre(od))
chk("fer : désignation, référence, résultats, hypothèse, croquis, « Comparer », « Références et hypothèses »",
    ordre(of) == ["designation", "reference", "resultats", "hypothese", "croquis", "comparer", "references"], ordre(of))
chk("les deux volets sont FERMÉS au chargement (aria-expanded false, contenu caché), pour les trois familles",
    all(repli(x, "brs-references") is not None for x in (o, od, of)) and repli(o, "brs-comparer") is not None and repli(of, "brs-comparer") is not None)
chk("UN croquis dans la fiche (la vue de côté) et UNE commande d'agrandissement, sur le croquis ; « Agrandir » montre les dessins en grand "
    "(tige : vue, coupe, profil ; coffrage et fer : vue, coupe)",
    all(dessins_de(fiche(x)) == ["brs_vue"] and fiche(x).count("data-pourquoi") == 1 for x in (o, od, of))
    and all(f'id="{i}"' in o["pourquoi"] for i in ("brs_vue_g", "brs_coupe_g", "brs_profil_g"))
    and all(f'id="{i}"' in od["pourquoi"] and f'id="{i}"' in of["pourquoi"] for i in ("brs_vue_g", "brs_coupe_g"))
    and "data-pourquoi" not in o["barre"] + o["bande"])
SORTIES = [o, od, of, M(famille="dywidag", article="26 FA 0105"), M(famille="dywidag", article="15 VA 0000"), M(famille="fer", nuance="B400", phi="30"),
           M(Fv="30", Ft="45"), M(tige="M12", classe="6.8", filetage="non_conforme"), M(recherche="xyz")]
chk("aucun chemin de fichier à l'écran (« .py », « acier/ », « beton/ »), ni dans la fiche ni dans « Agrandir »",
    not any(re.search(r"\.py\b|\bacier/|\bbeton/|api_web/", texte(x["tableau"]) + texte(x["pourquoi"])) for x in SORTIES),
    [re.findall(r"\S*\.py\b|\S*acier/\S*|\S*beton/\S*", texte(x["tableau"]))[:3] for x in SORTIES])
chk("ni « Détail du calcul » ni « Agrandir la fiche » (l'ancienne fiche) ; la fiche se montre par son HAUT après un clic "
    "(data-voir=\".brs-f\" data-voir-bloc=\"start\") et défile seule (data-defile, sa clé change avec la barre)",
    all("Détail du calcul" not in x["tableau"] and "Agrandir la fiche" not in x["tableau"] for x in (o, od, of))
    and 'data-voir=".brs-f" data-voir-bloc="start"' in o["tableau"] and 'data-voir=".brs-f" data-voir-bloc="start"' in od["tableau"]
    and 'data-voir=".brs-f" data-voir-bloc="start"' in of["tableau"]
    and re.search(r'class="bbl-f brs-f" aria-label="Fiche de la barre" data-defile="fiche" data-cle="tige\|M16\|8\.8\|roule"', fiche(o))
    and 'data-defile="tableau" data-cle="tige"' in o["tableau"] and 'data-cle="fer|BE500S|16"' in fiche(of))

# ============================================================================================ 3. la tige filetée
print("\n=== 3 · Tige filetée : la matrice, la fiche, « Vérifier mes efforts », « Comparer »")
CASE = re.compile(r'<td data-voir="\.brs-f" data-voir-bloc="start" ([^>]*)data-sel="([^"]*)"[^>]*><b>([^<]*)</b><small>([^<]*)</small></td>')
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
chk("filet taillé non conforme : chaque case × 0,85 (§3.6.1(3)), la légende et l'hypothèse de la fiche le disent",
    not ecarts_matrice(onc, 0.85) and "× 0,85" in onc["tableau"] and "valeurs × 0,85 (§3.6.1(3))" in conditions(onc), ecarts_matrice(onc, 0.85)[:2])
chk("la case de la sélection : M16 × 8.8 au départ (90,43 / 60,29), allumée, et chaque case choisit la tige ET la classe",
    re.search(r'<td data-voir="\.brs-f" data-voir-bloc="start" class="cur" data-sel="([^"]*)"[^>]*><b>90,43</b><small>60,29</small>', o["tableau"])
    and json.loads(html.unescape(re.search(r'class="cur" data-sel="([^"]*)"', o["tableau"]).group(1))) == {"tige": "M16", "classe": "8.8"}
    and 'data-axes="lc"' in o["tableau"])
o20 = M(tige="M20", classe="10.9")
chk("M20 × 10.9 : la case allumée 176,40 / 98,00 ; la fiche « Tige filetée M20 · classe 10.9 », « Traction ELU » 176,40 kN",
    bool(re.search(r'class="cur" data-sel="[^"]*"[^>]*><b>176,40</b><small>98,00</small>', o20["tableau"]))
    and "Tige filetée M20 · classe 10.9" in fiche(o20) and valeurs(o20)[0] == ("Traction ELU", "Ft,Rd", "176,40", "kN"), valeurs(o20))
chk("la fiche : la désignation « Tige filetée M16 · classe 8.8 », la référence commerciale (« M16 × 2 (pas gros ISO) · classe 8.8 (EN ISO 898-1) "
    "· filet roulé ») ; « Traction ELU » F_t,Rd = 90,43 kN et « Cisaillement ELU par plan » F_v,Rd = 60,29 kN",
    texte(re.search(r'<h3 class="brs-nom">(.*?)</h3>', fiche(o)).group(1)) == "Tige filetée M16 · classe 8.8"
    and texte(re.search(r'<p class="brs-ref">(.*?)</p>', fiche(o)).group(1)) == "Tige entièrement filetée M16 × 2 (pas gros ISO) · classe 8.8 (EN ISO 898-1) · filet roulé"
    and valeurs(o) == [("Traction ELU", "Ft,Rd", "90,43", "kN"), ("Cisaillement ELU par plan", "Fv,Rd", "60,29", "kN")], valeurs(o))
chk("l'hypothèse sous les résultats : à comparer à un effort ELU par tige, acier–acier (tableau 3.4) ; la SECTION au plan de cisaillement "
    "(A_s = 157 mm², un plan, α_v = 0,6) ; SANS BRAS DE LEVIER",
    "À comparer à un effort de calcul ELU par tige · assemblage acier–acier (EN 1993-1-8, tableau 3.4)" in conditions(o)
    and "Plan de cisaillement dans le filetage : As = 157 mm², un plan, αv = 0,6" in conditions(o).replace("\xa0", " ")
    and "Sans bras de levier : pièces serrées, la tige ne fléchit pas" in conditions(o), conditions(o))
chk("une classe dont l'ANB belge n'est pas relue (6.8) : l'hypothèse le dit sous les résultats ; pas pour 8.8",
    "Classe 6.8 : son admission par l'annexe nationale belge est à confirmer" in conditions(M(classe="6.8")) and "annexe nationale" not in conditions(o))
vol = repli(o, "brs-references") or ""
chk("« Références et hypothèses » : les formules avec leurs valeurs (π/4 × 14,124² ; 1 × 0,9 × 800 × 157 / 1,25 / 1 000), la nuance (f_ub, f_yb), "
    "la section, les coefficients (α_v, γ_M2, k), les documents (NBN EN 1993-1-8 2005 + AC:2009, tableau 3.4 ; NBN EN ISO 898-1 2013), sans lien "
    "vers une norme payante",
    "π/4 × 14,124²" in vol and f"1 × 0,9 × 800 × 157 / 1,25 / 1{C.FINE}000" in vol and all(s in vol for s in ("f<sub>ub</sub>", "f<sub>yb</sub>", "α<sub>v</sub>", "γ<sub>M2</sub>"))
    and "NBN EN 1993-1-8, calcul des assemblages, 2005 + AC:2009" in texte(vol) and "tableau 3.4 (Ft,Rd, Fv,Rd, interaction)" in texte(vol)
    and "NBN EN ISO 898-1" in texte(vol) and "href" not in vol, texte(vol)[:300])
chk("les valeurs CARACTÉRISTIQUES, dans le volet seulement, « pas un seuil » : F_t,Rk = 113,04 kN, F_v,Rk = 75,36 kN (0,9 · 800 · 157 ; 0,6 · 800 · 157)",
    fr2(0.9 * 800 * 157 / 1000) == "113,04" and fr2(0.6 * 800 * 157 / 1000) == "75,36" and "113,04" in vol and "75,36" in vol
    and texte(vol).count("pas un seuil") >= 2 and "113,04" not in fiche(o).replace(vol, ""))
cmp_t = comparer(o)
chk("« Comparer les valeurs » (tige) : « Résistance ELU » 90,43 / 60,29 à comparer à un effort de calcul ELU par tige ; « Admissible Bureau » "
    f"{fr2(90.432 / 1.5)} / {fr2(60.288 / 1.5)} (F_Rd / 1,5, écrits ici) à comparer à un effort de SERVICE par tige",
    cmp_t == [("Résistance ELU", "à comparer à un effort de calcul ELU par tige", ["90,43", "60,29"]),
              ("Admissible Bureau", "à comparer à un effort de service (non pondéré) par tige", [fr2(90.432 / 1.5), fr2(60.288 / 1.5)])], cmp_t)
note_t = texte(re.search(r'<p class="brs-cmp-n">(.*?)</p>', repli(o, "brs-comparer") or "", re.S).group(1))
chk("son origine et son domaine : la règle du bureau des boulons et chevilles (Garde-corps, Cornière), γ_F = 1,5 ; exacte pour des actions "
    "variables, NON CONSERVATIVE quand une action permanente favorable réduit l'effort ; l'interaction en service",
    "du garde-corps et de la cornière" in note_t and "γF = 1,5" in note_t and "non conservative" in note_t and "soulèvement" in note_t
    and "Fv,ser / Fv,adm + Ft,ser / (1,4 · Ft,adm) ≤ 1" in note_t, note_t)
chk("… et le RAPPORT CALCULÉ (03/12/2026) : le rapport ELU / service des charges de l'ouvrage peut remplacer 1,5 — de 1,35 (permanentes "
    "seules) à 1,5 (variables seules), 1,40 pour deux tiers de permanentes ; c'est le texte du moteur",
    "Rapport calculé : " + TF.RAPPORT_CALCULE in note_t and "1,40 pour deux tiers de permanentes" in note_t and "de 1,35" in note_t, note_t)
chk("l'inox : A2-70 · A4-70 · A4-80 « À confirmer » dans le volet ; au-dessus du tableau seulement quand on le cherche",
    "Inox (A2-70, A4-70, A4-80) : À confirmer" in texte(vol) and "brs-inox" not in o["tableau"] and "A2-70 · A4-70 · A4-80" in texte(M(recherche="a4-70")["tableau"]))


def outil(out) -> str:
    m = re.search(r'<section class="bbl-outil" aria-label="Vérifier mes efforts">.*?</section>', out["tableau"], re.S)
    return m.group(0) if m else ""


def ctl(out) -> dict:
    return {k: texte(v) for k, v in re.findall(r'<tr class="[^"]*" data-controle="(\w+)"><th>[^<]*</th><td class="eta">(.*?)</td>', outil(out))}


def verdict(out) -> str:
    return texte(re.search(r'<div class="bbl-vd">(.*?)</div>', outil(out), re.S).group(1))


chk("« Vérifier mes efforts » : l'outil des boulons, deux champs (efforts PAR TIGE, même combinaison ELU, 1 plan dans le filetage), en attente sans effort",
    "Vérifier mes efforts" in outil(o) and "efforts PAR TIGE, même combinaison ELU" in outil(o) and "1 plan dans le filetage" in outil(o)
    and verdict(o).startswith("En attente") and "par tige" in verdict(o) and 'data-param="Fv"' in outil(o) and 'data-param="Ft"' in outil(o))
RECETTE = [  # (paramètres, η attendus écrits ICI : cisaillement, traction, interaction ; verdict)
    (dict(tige="M16", classe="8.8", Fv="30", Ft="45"), (30 / 60.288, 45 / 90.432, 30 / 60.288 + 45 / (1.4 * 90.432)), "M16 8.8 conforme"),
    (dict(tige="M20", classe="8.8", Fv="47,04", Ft="98,784"), (0.5, 0.7, 1.0), "M20 8.8 conforme"),
    (dict(tige="M20", classe="8.8", Fv="0", Ft="141,12"), (0.0, 1.0, 1 / 1.4), "M20 8.8 conforme"),
    (dict(tige="M20", classe="8.8", Fv="75", Ft="50"), (75 / 94.08, 50 / 141.12, 75 / 94.08 + 50 / (1.4 * 141.12)), "M20 8.8 non conforme"),
    (dict(tige="M20", classe="8.8", filetage="non_conforme", Fv="47,04", Ft="98,784"), (47.04 / 79.968, 98.784 / 119.952, 47.04 / 79.968 + 98.784 / (1.4 * 119.952)),
     "M20 8.8 non conforme"),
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
xi = M(Ft="45")
chk("un champ INCOMPLET (F_t,Ed seul) : le contrôle de la traction se fait (0,498), le cisaillement et l'interaction attendent, le verdict aussi "
    "(un champ vide n'est pas 0)", ctl(xi) == {"cisaillement": "—", "traction": "0,498", "interaction": "—"} and verdict(xi).startswith("En attente")
    and "Fv,Ed" in verdict(xi), (ctl(xi), verdict(xi)))
x16, x12 = M(tige="M16", classe="8.8", Fv="30", Ft="45"), M(tige="M12", classe="8.8", Fv="30", Ft="45")
eta12 = 30 / (0.6 * 800 * 84.3 / 1.25 / 1000) + 45 / (1.4 * 0.9 * 800 * 84.3 / 1.25 / 1000)
chk(f"CHANGER DE BARRE après la saisie (M16 → M12, mêmes efforts) : le verdict est celui de la NOUVELLE barre (M12 8.8 non conforme, "
    f"interaction {eta12:.3f}, écrite ici) — aucun ancien verdict ne reste",
    verdict(x16).startswith("M16 8.8 conforme") and verdict(x12).startswith("M12 8.8 non conforme") and "M16" not in texte(outil(x12))
    and ctl(x12)["interaction"] == f"{eta12:.3f}".replace(".", ",") and x12["params"]["Fv"] == 30.0, (verdict(x12), ctl(x12)))
chk("un effort illisible : en attente, gardé dans le champ et dit", M(Fv="abc", Ft="10")["message"] and verdict(M(Fv="abc", Ft="10")).startswith("En attente"))

# ============================================================================================ 4. la tige de coffrage
print("\n=== 4 · Tige de coffrage : la gamme, la charge admissible du fabricant, aucun cisaillement")
ADM_P3 = {"15 FA 0105": 90, "20 FA 0105": 160, "26 FA 0105": 283, "12 FS 0000": 30, "15 FS 0000": 80, "15 VA 0000": 70, "20 FS 0000": 140, "26 ES 0000": 240}
MAX_P3 = {"15 FA 0105": 190, "20 FA 0105": 345, "26 FA 0105": 606, "12 FS 0000": 60, "15 FS 0000": 170, "15 VA 0000": 140, "20 FS 0000": 275, "26 ES 0000": 500}
LIGNE = re.compile(r'<tr[^>]*data-sel="([^"]*)" data-voir="\.brs-f" data-voir-bloc="start"><th class="nm[^"]*">([^<]*)<span class="brs-sous">(.*?)</span></th>'
                   r'<td class="brs-v"><b>([^<]*)</b></td></tr>')
lignes = LIGNE.findall(od["tableau"])
chk("les huit références de la brochure, chacune avec sa charge admissible publiée (« Working Load », p. 3) ; aucune colonne de cisaillement ; "
    "une ligne choisit la référence",
    len(lignes) == 8 and all(json.loads(html.unescape(s)) == {"article": ref} and v == str(ADM_P3[ref]) for s, ref, _sous, v in lignes)
    and "isaillement" not in texte(re.search(r"<thead>.*?</thead>", od["tableau"], re.S).group(0)), lignes[:2])
chk("les deux gammes distinguées par leur référence et nommées (DYWIDAG Threadbar, type FA ; MUKUSOL Threadbar, laminée à froid)",
    "DYWIDAG Threadbar <small>type FA, laminée à chaud" in od["tableau"] and "MUKUSOL Threadbar <small>laminée à froid" in od["tableau"]
    and [r for _s, r, *_ in lignes] == ["15 FA 0105", "20 FA 0105", "26 FA 0105", "12 FS 0000", "15 FS 0000", "15 VA 0000", "20 FS 0000", "26 ES 0000"])
chk("la fiche (15 FA 0105) : « DYWIDAG Threadbar 15 FA 0105 », la référence commerciale (Ø 15/17, St 900/1100, galvanisée 15 FA 0105/V) ; UN résultat : "
    "« Charge admissible fabricant » 90 kN",
    "DYWIDAG Threadbar 15 FA 0105" in fiche(od) and "Ø 15/17 mm · St 900/1100 · type FA, laminée à chaud · galvanisée : 15 FA 0105/V" in texte(fiche(od))
    and valeurs(od) == [("Charge admissible fabricant", "", "90", "kN")], valeurs(od))
chk("l'hypothèse dessous : traction axiale, à comparer à un effort de SERVICE, « Working Load » p. 3 ; aucun effort tranchant sur la tige (cônes, p. 12 et 15) ; "
    "les écrous et manchons de la série (90 kN, 80 kN pour 15 F 2002/90)",
    "Traction axiale, à comparer à un effort de service (non pondéré) · « Working Load », brochure p. 3" in conditions(od)
    and "Aucun effort tranchant sur la tige : le fabricant le fait reprendre par des cônes (p. 12 et 15)" in conditions(od)
    and "Écrous et manchons « 15 F… » : 90 kN sauf mention, 80 kN pour 15 F 2002/90 (p. 7 à 10)" in conditions(od), conditions(od))
vd_ = repli(od, "brs-references") or ""
chk("le volet : « Max Load » 190 kN sous son libellé d'origine (charge maximale publiée, pas un seuil) ; le recalcul A · f_tk = 194,39 kN (−2,3 %, "
    "« À confirmer ») et A · 900 = 159,04 kN ; le rapport ; la masse",
    "« Max Load » — charge maximale publiée, pas un seuil" in texte(vd_) and "190" in vd_ and "194,39" in vd_ and "−2,3 %" in texte(vd_)
    and "À confirmer" in texte(vd_) and "159,04" in vd_ and "1,44" in vd_, texte(vd_)[:300])
chk("les liens CLIQUABLES de la brochure et de la page du produit (organisme, document, édition, pages), dans un nouvel onglet",
    f'href="{DY.DOCUMENT_URL}" target="_blank" rel="noopener noreferrer"' in vd_ and f'href="{DY.PRODUIT_URL}"' in vd_
    and DY.DOCUMENT_URL == "https://concrete.dywidag.com/en/files/dywidag-formties-brochure" and "© 2023" in texte(vd_)
    and "p. 3 : gamme, « Working Load » et « Max Load »" in texte(vd_))
f26 = M(famille="dywidag", article="26 FA 0105")
chk("26 FA 0105 : l'accessoire gouverne (250 < 283 kN, p. 7 à 10) — un avertissement sous les résultats, sans répéter la ligne des accessoires",
    "Le montage est limité par ses accessoires, moins forts que la tige (283 kN) : Écrous et manchons « 26 E… » : 250 kN sauf mention, 200 kN pour "
    "26 E 2002/60 et 26 E 3005/120 (p. 7 à 10)." in texte(fiche(f26)) and "Écrous" not in conditions(f26), texte(fiche(f26))[:500])
chk("chaque référence : sa charge admissible dans la fiche, sa charge maximale dans le volet",
    all(valeurs(M(famille="dywidag", article=r))[0][2] == str(ADM_P3[r]) and f"{MAX_P3[r]}" in (repli(M(famille="dywidag", article=r), "brs-references") or "")
        for r in ADM_P3))
fm = texte(fiche(M(famille="dywidag", article="15 FS 0000")))
chk("MUKUSOL (15 FS 0000) : nuance non publiée — rien ne se recalcule, « À confirmer »", "nuance non publiée" in fm and "ne se recalcule pas" in fm)
chk("15 VA 0000 (inox) : ses accessoires « À confirmer »", "Accessoires de la 15 VA (inox) : charge non donnée dans la brochure — À confirmer"
    in conditions(M(famille="dywidag", article="15 VA 0000")))

# ============================================================================================ 5. le fer à béton
print("\n=== 5 · Fer à béton HA : la section, la traction ELU, l'ancrage à vérifier, « Comparer »")
LIGNE_F = re.compile(r'<tr[^>]*data-sel="([^"]*)" data-voir="\.brs-f" data-voir-bloc="start"><th class="nm[^"]*">(\d+)(?:<small[^>]*>\*</small>)?</th>'
                     r'<td>([^<]*)</td><td class="brs-v"><b>([^<]*)</b></td></tr>')
lf = LIGNE_F.findall(of["tableau"])


def ecarts_fers(out, fyk: float) -> list:
    """Les lignes du tableau des fers dont A_s (π·Ø²/4) ou N_Rd (A_s · f_yk / 1,15) ne sont pas ceux recalculés ici."""
    return [(d, a, nr) for _s, d, a, nr in LIGNE_F.findall(out["tableau"])
            if re.sub(r"\s", "", a) != f"{math.pi * int(d) ** 2 / 4:.0f}" or nr != fr2(math.pi * int(d) ** 2 / 4 * fyk / 1.15 / 1000)]


chk("les douze diamètres (6 à 40) : A_s = π·Ø²/4 et N_Rd = A_s·500/1,15 recalculés ici ; ni colonne Bureau ni colonne de cisaillement",
    len(lf) == 12 and not ecarts_fers(of, 500) and "Bureau" not in texte(re.search(r"<thead>.*?</thead>", of["tableau"], re.S).group(0))
    and "isaillement" not in texte(re.search(r"<thead>.*?</thead>", of["tableau"], re.S).group(0)), (len(lf), ecarts_fers(of, 500)[:2]))
chk("la fiche Ø 16 BE 500 S : « Fer à béton HA BE 500 S · Ø 16 » ; « Section nominale » 201,06 mm² et « Traction ELU » N_Rd = 87,42 kN",
    "Fer à béton HA BE 500 S · Ø 16" in fiche(of) and "Barre à verrous soudable BE 500 S (NBN A 24-302) · B500 classe B (haute ductilité)" in texte(fiche(of))
    and valeurs(of) == [("Section nominale", "As", fr2(math.pi * 64), "mm²"), ("Traction ELU", "NRd", fr2(math.pi * 64 * 500 / 1.15 / 1000), "kN")], valeurs(of))
lien = re.search(r'<a class="btn sm brs-ancrage" href="([^"]*)"', fiche(of))
chk("« Sous réserve d'un ancrage suffisant » juste sous les résultats, et « Vérifier l'ancrage · Ø 16 » : l'outil des ancrages, le Ø et la nuance "
    "présélectionnés (« bibliotheque-beton?rubrique=ancrages&fyk=500&phi=16 »)",
    conditions(of).startswith("Sous réserve d'un ancrage suffisant Vérifier l'ancrage · Ø 16") and lien
    and html.unescape(lien.group(1)) == "bibliotheque-beton?rubrique=ancrages&fyk=500&phi=16", (conditions(of)[:120], lien.group(1) if lien else None))
f28 = M(famille="fer", phi="28")
chk("Ø 28 (pas une ligne de l'outil des ancrages) : le lien n'impose pas de Ø (« Vérifier l'ancrage », fyk = 500)",
    html.unescape(re.search(r'class="btn sm brs-ancrage" href="([^"]*)"', fiche(f28)).group(1)) == "bibliotheque-beton?rubrique=ancrages&fyk=500"
    and "Vérifier l'ancrage</span>" in fiche(f28))
chk("ni formulaire d'ancrage ni joint de reprise dans la fiche (aucun champ, aucune longueur l_bd, aucun montage)",
    not re.search(r'data-param="(cas|surface|alpha|beton|adherence)"', of["tableau"]) and "joint de reprise" not in texte(fiche(of)).lower().replace(
        "ni joint de reprise", "") and "lbd" not in texte(fiche(of)))
cmp_f = comparer(of)
chk(f"« Comparer les valeurs » (fer) : « Résistance ELU » 87,42 (effort de calcul ELU) ; « Admissible Bureau » {fr2(math.pi * 64 * 500 / 1.5 / 1000)} "
    "= A_s · f_yk / 1,5 (effort de service), écrit ici ; le 1,5 porte sur f_yk, pas sur N_Rd",
    cmp_f == [("Résistance ELU", "à comparer à un effort de calcul ELU de traction", ["87,42"]),
              ("Admissible Bureau", "à comparer à un effort de service (non pondéré) de traction", [fr2(math.pi * 64 * 500 / 1.5 / 1000)])]
    and "Le 1,5 porte sur fyk, pas sur NRd" in texte(repli(of, "brs-comparer")) and "de la poutre, de la dalle et de la prédalle" in texte(repli(of, "brs-comparer")), cmp_f)
note_f = texte(re.search(r'<p class="brs-cmp-n">(.*?)</p>', repli(of, "brs-comparer") or "", re.S).group(1))
chk("son DOMAINE (03/12/2026) : elle ne couvre l'ELU que si l'effort ELU ne dépasse pas 1,30 fois l'effort de service ; au-delà elle admet trop — "
    f"3,5 % en permanent, 15 % en variable ; pour ce Ø 16 l'ELU admet {fr2(math.pi * 64 * 500 / 1.15 / 1.35 / 1000)} kN (permanentes seules) et "
    f"{fr2(math.pi * 64 * 500 / 1.15 / 1.5 / 1000)} kN (variables seules), recalculés ici — sous les 67,02 kN du Bureau, qui ne changent pas",
    "Domaine : ne couvre l'ELU que si l'effort ELU ne dépasse pas 1,30 fois l'effort de service" in note_f and "3,5 %" in note_f and "15 %" in note_f
    and fr2(math.pi * 64 * 500 / 1.15 / 1.35 / 1000) == "64,75" and fr2(math.pi * 64 * 500 / 1.15 / 1.5 / 1000) == "58,28"
    and "l'ELU admet 64,75" in note_f and "58,28" in note_f and cmp_f[1][2] == ["67,02"], note_f)
note_40 = texte(re.search(r'<p class="brs-cmp-n">(.*?)</p>', repli(M(famille="fer", phi="40"), "brs-comparer") or "", re.S).group(1))
chk("… et ces deux efforts suivent la barre choisie (Ø 40 : "
    f"{fr2(math.pi * 400 * 500 / 1.15 / 1.35 / 1000)} et {fr2(math.pi * 400 * 500 / 1.15 / 1.5 / 1000)} kN)",
    f"l'ELU admet {fr2(math.pi * 400 * 500 / 1.15 / 1.35 / 1000)}" in note_40 and fr2(math.pi * 400 * 500 / 1.15 / 1.5 / 1000) in note_40, note_40)
vf = repli(of, "brs-references") or ""
chk("le volet : N_k = A_s · f_yk = 100,53 kN « pas un seuil » ; les documents de Riva (édition 04/2021) et du SPW (Qualiroutes 4.24) avec leur lien ; "
    "l'EN 1992-1-1 (tableau 2.1N) sans lien",
    fr2(math.pi * 64 * 500 / 1000) == "100,53" and "100,53" in vf and "pas un seuil" in texte(vf) and f'href="{FE.RIVA_URL}"' in vf
    and f'href="{html.escape(FE.QUALIROUTES_URL)}"' in vf and "édition 04/2021" in texte(vf) and "tableau 2.1N (γs = 1,15)" in texte(vf), texte(vf)[:300])
o4 = M(famille="fer", nuance="B400")
chk("B400 : f_yk = 400 — les douze lignes recalculées ici (Ø 16 : N_Rd = 69,93 kN ; Bureau 53,62 kN) ; sa désignation belge « À confirmer »",
    not ecarts_fers(o4, 400) and len(LIGNE_F.findall(o4["tableau"])) == 12 and valeurs(o4)[1][2] == "69,93" and comparer(o4)[1][2] == ["53,62"]
    and "désignation belge n'est pas sourcée — À confirmer" in conditions(o4), ecarts_fers(o4, 400)[:2])
chk("Ø 6 et Ø 30 marqués hors de la gamme BE 500 S de Riva ; la fiche de Ø 30 le dit",
    len(re.findall(r'<small title="hors de la gamme BE 500 S', of["tableau"])) == 2 and "hors de la gamme BE 500 S" in texte(fiche(M(famille="fer", phi="30"))))

# ============================================================================================ 6. les bases
print("\n=== 6 · Les bases ne se mélangent jamais")


def bases(out) -> set:
    return {lib for lib, *_x in valeurs(out)}


chk("les résultats de la fiche : tige — Traction ELU, Cisaillement ELU par plan ; coffrage — Charge admissible fabricant (aucune ELU) ; fer — "
    "Section nominale, Traction ELU (aucune charge du fabricant) ; l'admissible Bureau jamais parmi eux (dans « Comparer », replié)",
    bases(o) == {"Traction ELU", "Cisaillement ELU par plan"} and bases(od) == {"Charge admissible fabricant"} and bases(of) == {"Section nominale", "Traction ELU"}
    and all("Bureau" not in fiche(x).split('data-repli="brs-comparer"')[0] for x in (o, of)), (bases(o), bases(od), bases(of)))
chk("le coffrage : aucune valeur ELU déduite (« ELU » n'y paraît que pour dire qu'aucune n'est publiée) ; aucune valeur Bureau",
    "ELU" not in re.sub(r"aucune résistance de calcul à l'ELU n'est publiée|pas de conversion ELS ↔ ELU", "", texte(fiche(od)))
    and "Bureau" not in texte(fiche(od)) and "data-repli=\"brs-comparer\"" not in fiche(od))

# ============================================================================================ 7. la recherche
print("\n=== 7 · La recherche : diamètre, classe ou nuance, référence — et rien trouvé")


def lignes_tige(out):
    return re.findall(r'<tr(?: class="on")?><th class="nm">(M\d+)<small>', out["tableau"])


def classes_tige(out):
    return re.findall(r'<th class="k" title="classe ([\d.]+)', out["tableau"])


chk("« M20 » : la seule ligne M20, les sept classes ; la sélection suit (M20 × 8.8)", lignes_tige(M(recherche="M20")) == ["M20"]
    and len(classes_tige(M(recherche="M20"))) == 7 and M(recherche="M20")["params"]["tige"] == "M20" and "Tige filetée M20 · classe 8.8" in fiche(M(recherche="M20")))
chk("« 8.8 » : la seule colonne 8.8, les treize tiges ; « 10.9 M24 » : une case, choisie", classes_tige(M(recherche="8.8")) == ["8.8"]
    and len(lignes_tige(M(recherche="8.8"))) == 13 and M(recherche="10.9 M24")["params"]["tige"] == "M24" and M(recherche="10.9 M24")["params"]["classe"] == "10.9")
o20fa = M(recherche="20 FA")
chk("« 20 FA » cherché dans les tiges : rien, et la famille où il trouve (« Tige de coffrage · 1 ») et « Effacer la recherche »",
    "Aucune tige ne répond" in texte(o20fa["tableau"]) and "Tige de coffrage · 1" in texte(o20fa["tableau"]) and "Effacer la recherche" in texte(o20fa["tableau"])
    and '"famille": "dywidag"' in html.unescape(o20fa["tableau"]))
chk("« 20 FA » dans le coffrage : la seule 20 FA 0105, choisie ; « 26,5 » : les deux 26,5 ; « mukusol » : les cinq ; « inox » : la 15 VA ; "
    "« coffrage » : les huit",
    [x[1] for x in LIGNE.findall(M(famille="dywidag", recherche="20 FA")["tableau"])] == ["20 FA 0105"]
    and M(famille="dywidag", recherche="20 FA")["params"]["article"] == "20 FA 0105"
    and [x[1] for x in LIGNE.findall(M(famille="dywidag", recherche="26,5")["tableau"])] == ["26 FA 0105", "26 ES 0000"]
    and len(LIGNE.findall(M(famille="dywidag", recherche="mukusol")["tableau"])) == 5
    and [x[1] for x in LIGNE.findall(M(famille="dywidag", recherche="inox")["tableau"])] == ["15 VA 0000"]
    and len(LIGNE.findall(M(famille="dywidag", recherche="coffrage")["tableau"])) == 8)
chk("« BE 500 », « ha16 », « Ø16 » dans les fers : la nuance, puis la seule ligne Ø 16",
    len(LIGNE_F.findall(M(famille="fer", recherche="BE 500")["tableau"])) == 12
    and [x[1] for x in LIGNE_F.findall(M(famille="fer", recherche="ha16")["tableau"])] == ["16"]
    and [x[1] for x in LIGNE_F.findall(M(famille="fer", recherche="Ø16")["tableau"])] == ["16"])
ob = M(famille="fer", recherche="B400")
chk("« B400 » alors que BE 500 S est ouverte : rien, et « Fer à béton HA · B400 · 12 » le propose", "Fer à béton HA · B400 · 12" in texte(ob["tableau"])
    and '"nuance": "B400"' in html.unescape(ob["tableau"]))
vides = {"tige": M(tige="M20", classe="10.9", recherche="xyz"), "dywidag": M(famille="dywidag", article="26 FA 0105", recherche="zz"),
         "fer": M(famille="fer", phi="25", recherche="99")}
chk("une recherche SANS RÉSULTAT efface la fiche, dans les trois familles : « Aucune barre choisie », ni valeur, ni croquis, ni outil, ni volet ; "
    "« Agrandir » vide ; aucune fiche figée",
    all("brs-f-vide" in fiche(x) and "Aucune barre choisie" in texte(fiche(x)) and not valeurs(x) and not dessins_de(fiche(x))
        and "bbl-outil" not in fiche(x) and "fo-repli" not in fiche(x) and x["pourquoi"] == "" and x["fiche"] is None
        and 'data-cle=""' in fiche(x) for x in vides.values())
    and "176,40" not in vides["tige"]["tableau"] and "283" not in vides["dywidag"]["tableau"], {k: texte(fiche(v))[:80] for k, v in vides.items()})
chk("… et la sélection reste dans l'adresse : effacer la recherche rend la barre choisie (M20 × 10.9)",
    vides["tige"]["params"]["tige"] == "M20" and vides["tige"]["params"]["classe"] == "10.9" and "Tige filetée M20 · classe 10.9" in fiche(M(tige="M20", classe="10.9")))
op = M(recherche=PIEGE)
chk("une recherche piégée est échappée partout (barre, tableau, fiche vide, adresse)", PIEGE not in op["barre"] and PIEGE not in op["tableau"]
    and html.escape(PIEGE) in op["tableau"] and op["params"]["recherche"] == PIEGE)

# ============================================================================================ 8. les dessins
print("\n=== 8 · Les dessins : textes dans leur dessin, aucun sur un autre, les efforts, les cotes sourcées")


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
        for grand in (False, True):
            yield f"Ø{d} vue{' grand' if grand else ''}", DB.vue_fer("v", d, grand)
            yield f"Ø{d} coupe{' grand' if grand else ''}", DB.coupe_fer("c", d, grand)


TOUS = list(dessins())
hors = [(n, h) for n, s in TOUS for h in textes_hors(s)]
chk(f"chaque texte tient dans la viewBox de son dessin ({len(TOUS)} dessins : 13 tiges × 3 vues, 8 références × 2, 12 fers × 2 ; fiche et « Agrandir »)",
    not hors, hors[:4])
sup = [(n, x) for n, s in TOUS for x in textes_superposes(s)]
chk("aucun texte n'en recouvre un autre (mêmes dessins)", not sup, sup[:4])
EFFORT = DB.EFFORT


def efforts(svg: str) -> tuple:
    """(flèches pleines d'effort dans la couleur des efforts, flèches en tirets de toute couleur)."""
    pointes = re.findall(r'<path d="M[^"]*Z" fill="([^"]*)" data-effort="(\w+)"/>', svg)
    return (pointes.count((EFFORT, "plein")), sum(1 for _c, n in pointes if n == "tirets"))


vt, vd2, vf2 = DB.vue_tige("v", TF.geometrie(16)), DB.vue_dywidag("v", DY.barre("15 FA 0105")), DB.vue_fer("v", 16)
chk("les EFFORTS dessinés : tige — la traction aux deux bouts et le cisaillement de part et d'autre du plan (4 flèches) ; coffrage et fer — la "
    "traction SEULE (2 flèches, aucune en tirets, aucun « cisaillement »)",
    efforts(vt) == (4, 0) and "traction" in texte(vt) and "cisaillement" in texte(vt) and "plan de cisaillement" in texte(vt)
    and efforts(vd2) == (2, 0) and "cisaillement" not in texte(vd2) and efforts(vf2) == (2, 0) and "cisaillement" not in texte(vf2)
    and all(efforts(s)[1] == 0 for _n, s in TOUS), (efforts(vt), efforts(vd2), efforts(vf2)))
ct, pt = DB.coupe_tige("c", TF.geometrie(16)), DB.profil_filet("p", TF.geometrie(16))
chk("les cotes de la tige M16 : P = 2 et d = 16 (vue) ; d, d₂ = 14,7, d_s = 14,12, d₃ = 13,55 et A_s = 157 mm² (coupe) ; 60°, P, d₂, d₃ (profil)",
    "P = 2" in texte(vt) and "d = 16" in texte(vt) and all(x in texte(ct) for x in ("d = 16", "d2 = 14,7", "ds = 14,12", "d3 = 13,55", "As = 157 mm²"))
    and all(x in texte(pt) for x in ("60°", "P = 2", "d2 = 14,7", "d3 = 13,55")), (texte(vt), texte(ct), texte(pt)))
chk("les SEULES cotes sourcées : coffrage — Ø nominal et Ø sur filets (p. 3), AUCUNE cote de pas (non publié) ; fer — le Ø nominal",
    "pas" not in texte(vd2) and "Ø nominal 15" in texte(vd2) and "Ø sur filets 17" in texte(vd2)
    and "Ø 17" in texte(DB.coupe_dywidag("c", DY.barre("15 FA 0105"))) and "Ø 15 nominal" in texte(DB.coupe_dywidag("c", DY.barre("15 FA 0105")))
    and "Ø 16 nominal" in texte(vf2) and "Ø 16 nominal" in texte(DB.coupe_fer("c", 16)), (texte(vd2), texte(vf2)))
chk("le profil du filet à ses cotes : crête P/8, flancs à 60° (sommet du creux à 7H/8), fond P/6 sur d₃ — la silhouette d'un pas recalculée ici",
    DB._dents(0, 2.0, 2.0, 0.0, 0.0, 1.0)[:4] == [(0, 0.0), (0.125, 0.0), (0.8333333333333334, 1.0), (1.1666666666666667, 1.0)], DB._dents(0, 2.0, 2.0, 0.0, 0.0, 1.0)[:4])

# ============================================================================================ 9. mutations
print("\n=== 9 · Mutations : chacune fait rougir son contrôle")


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


with Abime(BR, ADMISSIBLE_FABRICANT=BR.TRACTION_ELU):
    chk("mutation « la charge admissible du fabricant étiquetée ELU » : le contrôle des bases rougit", bases(M(famille="dywidag")) != {"Charge admissible fabricant"})
with Abime(TF, K_TAILLE_NON_CONFORME=1.0, FILETAGES={**TF.FILETAGES, "non_conforme": (TF.FILETAGES["non_conforme"][0], 1.0, TF.FILETAGES["non_conforme"][2])}):
    chk("mutation « le filet non conforme sans 0,85 » : la matrice ne vaut plus 0,85 × la matrice roulée", bool(ecarts_matrice(M(filetage="non_conforme"), 0.85)))
with Abime(BR, SUJET_TIGE=dict(BR.SUJET_TIGE, titre="Vérifier une tige")):
    chk("mutation « l'outil garde son ancien nom » : « Vérifier mes efforts » disparaît", not outil(M()))
_jet = BR.jetons
with Abime(BR, jetons=lambda r: [j for j in _jet(r) if not re.fullmatch(r"m?\d+", j)]):
    chk("mutation « la recherche ne lit plus les diamètres » : « M20 » montre les treize tiges", lignes_tige(M(recherche="M20")) != ["M20"])
with Abime(DBB._Emprise, texte=lambda self, *a, **k: None):
    chk("mutation « les textes hors de l'emprise » : des textes sortent de leur dessin", any(textes_hors(s) for _n, s in list(dessins())[:12]))
with Abime(FE, GAMMA_S_BUREAU=1.15):
    chk("mutation « le Bureau prend le γ_s de l'ELU » : la valeur Bureau du fer (A_s·500/1,5) rougit", comparer(M(famille="fer"))[1][2] != [fr2(math.pi * 64 * 500 / 1.5 / 1000)])
with Abime(FE, GAMMA_S=1.0):
    chk("mutation « N_Rd sans γ_s » : le recalcul de N_Rd (A_s·500/1,15) rougit", bool(ecarts_fers(M(famille="fer"), 500)))
with Abime(FE, GAMMA_G_ELU=1.5):
    chk("mutation « γ_G = 1,5 dans le domaine du fer » : l'effort de service admis par l'ELU en permanent n'est plus 64,75 kN à l'écran",
        "l'ELU admet 64,75" not in texte(repli(M(famille="fer"), "brs-comparer")))
with Abime(FE, DOMAINE_BUREAU="toujours valable"):
    chk("mutation « le domaine du fer effacé » : la limite 1,30 n'est plus écrite sous « Admissible Bureau »",
        "1,30 fois l'effort de service" not in texte(repli(M(famille="fer"), "brs-comparer")))
with Abime(TF, RAPPORT_CALCULE="aucun"):
    chk("mutation « le rapport calculé effacé » : la ligne de la tige ne dit plus 1,40", "1,40 pour deux tiers" not in texte(repli(M(), "brs-comparer")))
with Abime(TF, GAMMA_F_BUREAU=1.0):
    chk("mutation « le Bureau sans γ_F (R_Rd tel quel) » : l'admissible Bureau de la tige rougit", comparer(M())[1][2] != [fr2(90.432 / 1.5), fr2(60.288 / 1.5)])
with Abime(DY, BARRES=tuple(b[:6] + (b[6] + 1,) + b[7:] if b[0] == "20 FA 0105" else b for b in DY.BARRES)):
    chk("mutation « une charge admissible recopiée de travers (161 kN) » : la relecture de la brochure rougit",
        any(v != str(ADM_P3[ref]) for _s, ref, _sous, v in LIGNE.findall(M(famille="dywidag")["tableau"])))
with Abime(BR, VOIR=' data-voir=".brs-f"'):
    chk("mutation « le clic ne demande plus le haut de la fiche » : le contrôle data-voir-bloc rougit", 'data-voir-bloc="start"' not in M()["tableau"])
_sr = BR._sans_resultat
with Abime(BR, _sans_resultat=lambda r, t, c: dict(_sr(r, t, c), fiche=fiche(M(tige=r["tige"], classe=r["classe"])))):
    chk("mutation « une recherche vide garde l'ancienne fiche » : le contrôle « la fiche s'efface » rougit", "brs-f-vide" not in fiche(M(recherche="xyz")))
chk("après les mutations, la rubrique est revenue (M16 8.8 : 90,43 ; coffrage : la charge admissible ; fer : 87,42 et le Bureau 67,02)",
    "<b>90,43</b><small>60,29</small>" in M()["tableau"] and bases(M(famille="dywidag")) == {"Charge admissible fabricant"}
    and comparer(M(famille="fer"))[1][2] == ["67,02"] and "brs-f-vide" in fiche(M(recherche="xyz")))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
