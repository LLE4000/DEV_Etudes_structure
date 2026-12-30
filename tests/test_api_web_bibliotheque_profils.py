# -*- coding: utf-8 -*-
"""La rubrique « Profilés » de la Bibliothèque Acier après sa REFONTE du 01/12/2026 (api_web/biblio_profils.py ;
docs/site/BIBLIOTHEQUES.md § 2.3, révision du 01/12/2026), vérifiée en Python ordinaire. La suite sœur
tests/test_api_web_bibliotheque_acier.py garde ce qui n'a pas changé (le tableau = celui du catalogue cellule par cellule,
les gestes, les refus doux, les mutations « aucune copie »).

1. La barre COMPACTE : la recherche, les séries courantes, « Filtres » (unités dites), « Affichage » (colonnes, lignes,
   tri, ordre), ce qui est posé (filtres, tri) en pastilles qu'un clic retire, le nombre de profilés, les familles ;
   chaque paramètre écrit est relu. Une recherche qui ne trouve rien dans les familles cochées offre de chercher partout.
2. L'APERÇU du profilé choisi : nom, masse, famille, dimensions ; la section dessinée avec ses axes et TOUTES ses cotes
   (h, b, t_w, t_f, r — ou leurs équivalents : r₁ et r₂, t, Ø, r_ext et r_int) lues dans le fichier relu À PART ; A, I,
   W_el, W_pl, i sur les deux axes ; u-v d'une cornière ; I_t, W_t d'un creux ; « Agrandir la fiche ». HEA 100, UPE,
   UPN, IPN, L, L inégale, RHS, SHS formé à froid, CHS — et les cinq IPE 750, cinq sections distinctes dessinées à leur
   hauteur exacte (h = 779 mm pour le 750 × 220), au rayon du fichier.
3. La fiche AGRANDIE : chaque propriété présente avec sa formule ou sa définition ; chaque propriété absente ou sans
   objet DITE avec sa raison (W_t d'un I, I_w et A_v d'une cornière, y_s et z_s, c_w/t_w d'un tube rond) ; la méthode de
   I_t, la remarque propre au profilé (HL 1100), les sources (calcul, contrôle).
4. Les adresses d'avant la refonte se relisent à l'identique ; le dessin ORDINAIRE (le module « Catalogue des profilés »,
   masqué) n'a pas bougé d'un octet (empreinte prise avant la refonte, hors IPE 750 dont les données changent).
5. Mutations : un dessin sans ses cotes complètes, des propriétés absentes tues, un filtre sans unité, une copie des
   valeurs dans l'aperçu — chacune fait rougir son contrôle.

    /usr/bin/python3.12 tests/test_api_web_bibliotheque_profils.py
"""
import hashlib
import html
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier.profiles import catalogue as CAT  # noqa: E402
from acier.profiles import consultation as CO  # noqa: E402
from acier.profiles import familles as F  # noqa: E402
from acier.profiles import designation as DSG  # noqa: E402
from api_web import biblio_acier as B  # noqa: E402
from api_web import biblio_profils as BP  # noqa: E402
from api_web import catalogue as CW  # noqa: E402
from api_web import dessin_catalogue as D  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


ESPACES = re.compile(r"[\s   ]+")


def texte(h: str) -> str:
    return ESPACES.sub(" ", html.unescape(re.sub(r"<[^>]+>", " ", h or ""))).strip()


def compact(h: str) -> str:
    return ESPACES.sub("", html.unescape(re.sub(r"<[^>]+>", "", h or "")))


def nombre_fr(v: float, n: int) -> str:
    """Un nombre écrit comme le catalogue l'écrit, sans espaces (on compare des chiffres) — écrit ici à part."""
    return f"{v:,.{n}f}".replace(",", "").replace(".", ",")


def textes_svg(svg: str) -> list:
    """Les textes d'un dessin, indices compris (« t<tspan>w</tspan> = 5 » → « tw = 5 »)."""
    return [compact(re.sub(r"<tspan[^>]*>", "", t)) for t in re.findall(r"<text[^>]*>(.*?)</text>", svg, re.S)]


def svg_de(h: str, ident: str) -> str:
    m = re.search(rf'<svg id="{ident}".*?</svg>', h, re.S)
    return m.group(0) if m else ""


def cote(v: float) -> str:
    """Une dimension écrite comme sur le dessin : 96, 7,5, 168,3 (écrite ici à part)."""
    return f"{float(v):.2f}".rstrip("0").rstrip(".").replace(".", ",")


with open(os.path.join(RACINE, "acier", "donnees", "profiles.json"), encoding="utf-8") as f:
    FICHIER = {p["nom"]: p for p in json.load(f)["profils"]}
# (lot DH, étape 4, P11, K4.7) le nom ÉCRIT d'une ligne (« IPE 750×134 ») → sa clé du catalogue
DSG_CLE = {DSG.ecrite(n): n for n in FICHIER}


def ouvrir(nom: str, **plus) -> dict:
    p = FICHIER[nom]
    return B.consulter("profils", {"familles": p["famille"], "profil": nom, **plus})


# ============================================================================================ 1. la barre compacte
print("=== 1 · La barre compacte")
o = B.consulter("profils", {})
barre = o["barre"]
lignes = re.findall(r'<div class="bib-barre-l">', barre)
chk("deux lignes : la recherche, les séries courantes, « Filtres », « Affichage » et le nombre de profilés ; puis les familles",
    len(lignes) == 2 and barre.index('data-param="recherche"') < barre.index('data-garde="filtres"') < barre.index('data-garde="affichage"')
    < barre.index("bib-compte") < barre.index('data-param="familles"') and 'data-param="courants"' in barre, len(lignes))
n_def = len(CW._vue(BP._lire_profils({})[1])["liste"])
chk(f"le nombre de profilés de la liste est écrit dans la barre ({n_def})", f"{nombre_fr(n_def, 0)}profilés" in compact(barre), compact(barre)[-80:])
aff = barre.split('data-garde="affichage"')[1].split("</details>")[0]
chk("« Affichage » porte les colonnes (39 pastilles), les lignes (100 · 200 · 500 · Toutes, « Lignes · n sur N ») et le tri avec son select",
    'data-param="colonnes"' in aff and 'data-param="lignes"' in aff and 'data-param="tri"' in aff and "Lignes · " in aff
    and len(re.findall(r'data-valeur="[^"]*" aria-pressed', aff.split('data-param="colonnes"')[1])) >= len(CO.cles_colonnes()))
fil = barre.split('data-garde="filtres"')[1].split("</details>")[0]
chk("« Filtres » porte le premier filtre (la propriété, avec son unité dans chaque option : « Iy (cm⁴) »)",
    'data-param="f1"' in fil and "Iy (cm⁴)" in fil and "Masse (kg/m)" in fil)
chk("la familles : 21 pastilles courtes (le libellé et le nombre au survol), groupées, « Toutes », « Aucune »",
    len(re.findall(r'title="[^"]*· \d+ profilés?"', barre.split('data-param="familles"')[1])) == len(CO.toutes_familles())
    and 'title="Poutrelles HE A · 24 profilés"' in barre and ">Toutes<" in barre and ">Aucune<" in barre)
# les familles cochées à l'ouverture (retour du propriétaire, 01/12/2026) : IPE, HEA, HEB, UPN seulement — écrites ici à part
DEFAUT = {"IPE", "HEA", "HEB", "UPN"}
allumees = re.findall(r'aria-pressed="true"[^>]*><span class="bib-pt">([^<]+)</span>', barre.split('data-param="familles"')[1])
fams_lignes = {FICHIER[n]["famille"] for n in re.findall(r'<tr[^>]*data-sel="\{&quot;profil&quot;: &quot;([^&]+)&quot;\}"', o["tableau"])}
chk(f"à l'ouverture, IPE, HEA, HEB et UPN seulement sont cochées (l'adresse les écrit, leurs pastilles seules allumées, le tableau n'a "
    f"qu'elles : {n_def} profilés)", set(o["params"]["familles"].split(",")) == DEFAUT and set(allumees) == DEFAUT and fams_lignes == DEFAUT,
    (o["params"]["familles"], allumees, sorted(fams_lignes)))
h3 = B.consulter("profils", {"profil": "HEM 300"})
chk("« profil=HEM 300 » sans « familles » (HEM n'est pas cochée par défaut) : sa famille se coche, sa ligne est allumée, l'aperçu "
    "l'ouvre, sans message", set(h3["params"]["familles"].split(",")) == DEFAUT | {"HEM"} and h3["params"]["profil"] == "HEM 300"
    and '<th class="nm cur">HEM 300</th>' in h3["tableau"] and '<b class="bib-val">HEM 300<small>' in h3["bande"] and h3["message"] is None,
    (h3["params"]["familles"], h3["params"]["profil"], h3["message"]))
h4 = B.consulter("profils", {"familles": "IPE,HEA,HEB,HEM,UPE,UPN,L,LI,CHS,SHS,RHS"})
h5 = B.consulter("profils", {"familles": "IPE,HEA", "profil": "HEM 300"})
chk("… une adresse qui porte « familles » garde les siennes (les onze d'avant la refonte ; « IPE,HEA » avec HEM 300 : HEM n'est pas "
    "cochée pour elle, le premier de la liste s'ouvre — la règle du catalogue)",
    h4["params"]["familles"] == "IPE,HEA,HEB,HEM,UPE,UPN,L,LI,CHS,SHS,RHS" and h5["params"]["familles"] == "IPE,HEA" and h5["params"]["profil"] == "IPE 80",
    (h4["params"]["familles"], h5["params"]["familles"], h5["params"]["profil"]))
# la colonne « Famille » : masquée par défaut (le nom du profilé dit sa famille), proposée dans « Affichage », décochée
cols0 = o["params"]["colonnes"]
chk("la colonne « Famille » est masquée par défaut ; « Affichage » la propose, décochée — un clic l'ajoute en gardant les colonnes",
    'class="fa"' not in o["tableau"] and re.search(rf'data-valeur="famille,{re.escape(cols0)}" aria-pressed="false" title="La famille[^"]*">'
                                                   r'<span class="bib-pt">Famille</span>', aff) is not None, cols0)
of = B.consulter("profils", {"colonnes": "famille,h,b"})
corps_f = of["tableau"].split("<tbody>")[1]
fa = re.findall(r'<td class="fa">([^<]+)</td>', corps_f)
chk("… demandée (« colonnes=famille,h,b »), elle revient après le nom, une cellule par ligne (la famille du profilé) ; l'adresse la "
    "garde, et chaque pastille de colonne aussi", of["params"]["colonnes"] == "famille,h,b" and '<th class="fa">Famille</th>' in of["tableau"]
    and len(fa) == corps_f.count("<tr") and set(fa) == DEFAUT and 'data-valeur="famille,h,b,tw" aria-pressed="false"' in of["barre"]
    and re.search(r'data-valeur="h,b" aria-pressed="true" title="La famille', of["barre"]) is not None, (of["params"]["colonnes"], len(fa)))
o2 = B.consulter("profils", {"familles": "IPE,HEA,HEB", "f1": "Iy", "min1": "8000", "f2": "A", "min2": "50", "max2": "120", "tri": "masse", "ordre": "decroissant"})
b2 = o2["barre"]
poses = re.findall(r'<span class="bib-pose" data-param="([^"]+)"><button type="button" class="fchip[^"]*" data-valeur="([^"]*)"[^>]*><span class="bib-pt">(.*?)</span>', b2)
chk("ce qui est posé est visible menus fermés, AVEC son unité : « I_y ≥ 8 000 cm⁴ », « 50 ≤ A ≤ 120 cm² », « tri : masse ↓ » ; un clic le retire (valeur vide)",
    [(k, v) for k, v, _ in poses] == [("f1", ""), ("f2", ""), ("tri", "")]
    and compact(poses[0][2]) == "Iy≥8000cm⁴" and compact(poses[1][2]) == "50≤A≤120cm²" and compact(poses[2][2]) == "tri:Masse↓", poses)
chk("« Filtres · 2 » : le menu dit combien de filtres bornent la liste", re.search(r'<span>Filtres</span><b class="bib-plus-k">2</b>', b2) is not None)
r3 = B.consulter("profils", {**o2["params"], "f1": ""})
chk("retirer la pastille du premier filtre : il tombe, le second passe devant (sans trou), le tri reste",
    r3["params"]["f1"] == "A" and r3["params"]["min1"] == 50.0 and r3["params"]["f2"] == "" and r3["params"]["tri"] == "masse", r3["params"])
r4 = B.consulter("profils", {**o2["params"], "tri": ""})
chk("retirer la pastille du tri : l'ordre du catalogue revient, les filtres restent", r4["params"]["tri"] == "" and r4["params"]["f1"] == "Iy")
chk("chaque paramètre de la barre est relu (data-param ↔ params), menus compris",
    set(re.findall(r'data-param="([^"]+)"', b2)) <= set(o2["params"]), set(re.findall(r'data-param="([^"]+)"', b2)) - set(o2["params"]))
chk("aucun <label> de la barre ne contient de bouton", not any("<button" in x for x in re.findall(r"<label\b.*?</label>", b2, re.S)))
# cohérence : la liste filtrée, triée, aux séries cochées — et le plus léger est pris dans CETTE liste
L2, r2 = BP._lire_profils(o2["params"])
lst = CW._vue(r2)["liste"]
bon_ordre = all(a["masse"] >= b["masse"] for a, b in zip(lst, lst[1:]))
bornes = all(q["Iy"] >= 8000 and 50 <= q["A"] <= 120 and q["famille"] in ("IPE", "HEA", "HEB") for q in lst)
leger = min(lst, key=lambda q: q["masse"])["nom"]
chk(f"un résultat cohérent : {len(lst)} profilés, tous dans les bornes et les familles cochées, triés par masse décroissante ; le plus "
    f"léger ({leger}) est pris dans la liste filtrée et porte ★", lst and bon_ordre and bornes and f'{html.escape(leger)}<i class="mk"' in o2["tableau"])
o5 = B.consulter("profils", {"familles": "IPE,HEA,HEB", "courants": "1", "recherche": "IPE"})
chk("les séries courantes : la recherche « IPE » n'y trouve ni IPE A, ni IPE O, ni IPE 750 peu courants — que les séries cochées",
    all(FICHIER[DSG_CLE[n]]["courant"] for n in re.findall(r'<th class="nm[^"]*">([^<]+)', o5["tableau"])))
o6 = B.consulter("profils", {"recherche": "HD 400"})
chk("« HD 400 » dans les familles par défaut (HD non cochée) : le tableau vide le dit, et offre de chercher dans toutes les familles "
    "(data-sel, le nombre de profilés trouvés)",
    "bib-vide" in o6["tableau"] and re.search(r'data-sel="([^"]*)"[^>]*>.*?Chercher dans toutes les familles · (\d+) profilés?', o6["tableau"], re.S) is not None)
m6 = re.search(r'data-sel="([^"]*)"', o6["tableau"])
o7 = B.consulter("profils", {**o6["params"], **json.loads(html.unescape(m6.group(1)))}) if m6 else None
chk("… un clic coche toutes les familles : les HD 400 apparaissent", o7 is not None and "HD 400x" in o7["tableau"].replace("×", "x"))
chk("… rien n'est offert quand la recherche ne trouve rien nulle part", "Chercher dans toutes" not in B.consulter("profils", {"recherche": "zzz"})["tableau"])

# ============================================================================================ 2. l'aperçu
print("\n=== 2 · L'aperçu du profilé choisi")
# ce que le dessin doit coter, famille par famille — les noms des cotes écrits ici à part
COTES = {
    "I": [("h", "h"), ("b", "b"), ("tw", "tw"), ("tf", "tf"), ("r", "r")],
    "I_conique": [("h", "h"), ("b", "b"), ("tw", "tw"), ("tf", "tf"), ("r1", "r1"), ("r2", "r2")],
    "U": [("h", "h"), ("b", "b"), ("tw", "tw"), ("tf", "tf"), ("r", "r")],
    "U_conique": [("h", "h"), ("b", "b"), ("tw", "tw"), ("tf", "tf"), ("r1", "r1"), ("r2", "r2")],
    "L": [("h", "h"), ("b", "b"), ("t", "t"), ("r1", "r1"), ("r2", "r2")],
    "creux_rect": [("h", "h"), ("b", "b"), ("t", "t")],
    "creux_rond": [("d", "Ø"), ("t", "t")],
}
RAYONS_CREUX = {"SHS": (1.5, 1.0), "RHS": (1.5, 1.0)}          # EN 10210-2 : r_ext = 1,5·t, r_int = t (écrit ici à part)


def ecarts_apercu(nom: str) -> list:
    """Tout ce que l'aperçu d'un profilé doit montrer, relu dans le FICHIER : [écarts]."""
    p = FICHIER[nom]
    fam = F.FAMILLES[p["famille"]]
    out = B.consulter("profils", {"familles": p["famille"], "profil": nom})
    bande = out["bande"]
    ec = []
    m = re.search(r'<b class="bib-val">(.*?)<small>(.*?)</small></b>', bande, re.S)
    # (lot DH, étape 4, P11, K4.7 — le contrôle suit) le nom ÉCRIT (« L 100×100×10 », ``designation.ecrite``)
    if not m or compact(m.group(1)) != compact(DSG.ecrite(nom)) or compact(m.group(2)) != nombre_fr(p["masse"], 1) + "kg/m":
        ec.append(("nom, masse", m.groups() if m else None))
    # sous le nom : la norme et la série — ni le libellé de la famille (le nom la dit), ni la ligne des dimensions (le dessin
    # coté et la fiche les donnent) : retour du propriétaire, 01/12/2026
    tete = re.search(r'<span class="bib-pf-f">(.*?)</span>', bande, re.S)
    if not tete or texte(tete.group(1)) != f'{fam["norme"]} · série {"courante" if p["courant"] else "peu courante"}':
        ec.append(("norme et série", texte(tete.group(1)) if tete else None))
    if fam["libelle"] in html.unescape(bande):
        ec.append("le libellé de la famille (doublon du nom)")
    svg = svg_de(bande, "bib_apr")
    tx = textes_svg(svg)
    for cle, sym in COTES[fam["forme"]]:
        attendu = (f"Ø{cote(p['dims'][cle])}" if sym == "Ø" else f"{sym}={cote(p['dims'][cle])}")
        if attendu not in tx:
            ec.append(("cote", attendu))
    if fam["forme"] == "creux_rect":
        t = p["dims"]["t"]
        if p["famille"] in RAYONS_CREUX:
            k_e, k_i = RAYONS_CREUX[p["famille"]]
            re_, ri = k_e * t, k_i * t
        else:                                                    # EN 10219-2 : 2t (t ≤ 6), 2,5t (≤ 10), 3t ; r_int = r_ext − t
            re_ = 2 * t if t <= 6 else (2.5 * t if t <= 10 else 3 * t)
            ri = re_ - t
        for a in (f"rext={cote(re_)}", f"rint={cote(ri)}"):
            if a not in tx:
                ec.append(("rayon du creux", a))
    if not ({"y", "z"} <= set(tx)):
        ec.append("axes y-y, z-z")
    if fam["forme"] == "L" and not {"u", "v", "G"} <= set(tx):
        ec.append("axes u, v, G d'une cornière")
    if fam["forme"] in ("U", "U_conique") and not {"G", "S"} <= set(tx):
        ec.append("G et S d'un U")
    # les propriétés principales, sur les deux axes, relues dans le fichier
    pp = compact(bande.split('class="bib-pf-p"')[1]) if 'class="bib-pf-p"' in bande else ""
    for cle, nd in (("A", 2), ("masse", 1), ("Iy", 1), ("Iz", 1), ("Wel_y", 1), ("Wel_z", 1), ("Wpl_y", 1), ("Wpl_z", 1), ("iy", 2), ("iz", 2)):
        if nombre_fr(p[cle], nd) not in pp:
            ec.append(("propriété", cle, nombre_fr(p[cle], nd)))
    if fam["forme"] == "L" and not all(nombre_fr(p[c], 1) in pp for c in ("Iu", "Iv")):
        ec.append("I_u, I_v d'une cornière")
    if fam["groupe"] == "creux" and not all(nombre_fr(p[c], n_) in pp for c, n_ in (("It", 2), ("Wt", 1))):
        ec.append("I_t, W_t d'un creux")
    if not re.search(r'<button[^>]*data-pourquoi="1"[^>]*aria-label="Agrandir la fiche"', bande) or "disabled" in bande:
        ec.append("« Agrandir la fiche »")
    if D.legende(p) in html.unescape(bande) or 'class="bib-pf-d"' in bande:
        ec.append("la ligne des dimensions (doublon du dessin coté)")
    return ec


TEMOINS = ["HEA 100", "IPE 300", "UPE 200", "UPN 200", "UPN 400", "IPN 200", "L 100x100x10", "L 100x65x8", "RHS 200x100x8",
           "SHS 100x100x5 (froid)", "CHS 168.3x6.3", "HL 1100 A"] + [n for n in FICHIER if n.startswith("IPE 750")]
pb = {n: e for n in TEMOINS if (e := ecarts_apercu(n))}
chk(f"l'aperçu de {len(TEMOINS)} profilés (I, IPN, UPE, UPN, L, L inégale, RHS, SHS formé à froid, CHS, HL, les cinq IPE 750) : nom et masse, "
    "la norme et la série (ni le libellé de la famille, ni la ligne des dimensions : doublons), la section cotée de TOUTES ses "
    "dimensions (lues dans le fichier), ses axes, ses propriétés principales sur les deux axes, « Agrandir la fiche »", not pb, list(pb.items())[:3])
h100 = textes_svg(svg_de(ouvrir("HEA 100")["bande"], "bib_apr"))
chk("HEA 100 (recette) : h = 96, b = 100, t_w = 5, t_f = 8, r = 12 sur le dessin de l'aperçu",
    all(x in h100 for x in ("h=96", "b=100", "tw=5", "tf=8", "r=12")), h100)
ipe750 = sorted((n for n in FICHIER if n.startswith("IPE 750")), key=lambda n: FICHIER[n]["dims"]["h"])
hs = [FICHIER[n]["dims"]["h"] for n in ipe750]
dess = {n: textes_svg(svg_de(ouvrir(n)["bande"], "bib_apr")) for n in ipe750}
chk(f"les cinq IPE 750 : cinq sections distinctes, chacune dessinée à SA hauteur ({', '.join(cote(h) for h in hs)} mm) et à son rayon "
    f"(r = {cote(FICHIER[ipe750[0]]['dims']['r'])}), pas à la hauteur nominale 750",
    len(ipe750) == 5 and len(set(map(tuple, (sorted(FICHIER[n]["dims"].items()) for n in ipe750)))) == 5
    and all(f"h={cote(FICHIER[n]['dims']['h'])}" in dess[n] and f"r={cote(FICHIER[n]['dims']['r'])}" in dess[n] for n in ipe750)
    and "h=779" in dess["IPE 750x220"], {n: [x for x in dess[n] if x.startswith(("h=", "r="))] for n in ipe750})
o = B.consulter("profils", {"familles": "aucune"})
chk("aucun profilé : l'aperçu le dit (« Aucun profilé », la raison), « Agrandir la fiche » grisé",
    "Aucun profilé" in o["bande"] and "aucune famille cochée" in o["bande"] and re.search(r'data-pourquoi="1"[^>]*disabled', o["bande"]) is not None)
leg = B.consulter("profils", {"familles": "IPE,HEA,HEB", "f1": "Iy", "min1": "8000", "profil": "HEB 300"})
chk("un filtre posé : l'aperçu nomme le plus léger qui le satisfait et offre de l'ouvrir (data-sel)",
    "plus léger qui satisfait les filtres" in leg["bande"] and re.search(r'<button[^>]*data-sel="[^"]*"[^>]*>Ouvrir ', leg["bande"]) is not None)
# l'angle des axes principaux d'une cornière s'écrit collé à son signe (« α = 45,0° », pas « 45,0 ° » : relevé sur la
# capture du téléphone le 01/12/2026)
angles = {n: re.findall(r"α = (\S+?)(\s?)°", texte(ouvrir(n)["bande"])) for n in ("L 100x100x10", "L 100x65x8")}
chk("une cornière : l'angle de ses axes principaux, collé à son signe (« α = 45,0° »)",
    angles["L 100x100x10"] == [("45,0", "")] and all(len(a) == 1 and a[0][1] == "" for a in angles.values()), angles)

# ============================================================================================ 3. la fiche agrandie
print("\n=== 3 · La fiche agrandie")


def ecarts_fiche(nom: str, absentes_attendues: set) -> list:
    p = CAT.par_nom()[nom]
    pq = ouvrir(nom)["pourquoi"]
    ec = []
    props = [c for _g, ps in CO.fiche(p) for c, *_ in ps]
    if pq.count('<td class="s">') != len(props):
        ec.append(("propriétés présentes", pq.count('<td class="s">'), len(props)))
    x = re.findall(r'<tr class="x"><td class="s x">(.*?)</td><td class="n">—</td><td class="rg">(.*?)</td></tr>', pq, re.S)
    vues = {compact(s) for s, _ in x}
    attendues = {compact(CW.symbole(c)) for c in absentes_attendues}
    if vues != attendues or not all(len(texte(r_)) > 20 for _, r_ in x):
        ec.append(("absentes", sorted(vues), sorted(attendues)))
    if 'id="bib_sec"' not in pq or "Agrandir" in pq:
        ec.append("le dessin de la fiche")
    # (lot DH, étape 4, P11, K2.6 — le contrôle SUIT) la source se nomme « Catalogue du bureau, version … » : le chemin
    # du fichier du dépôt ne s'écrit plus là où l'on lit (tests/test_reperes_ecrans.py le garde)
    for mot in ("Propriétés :", "Contrôle :", "Catalogue du bureau, version"):
        if mot not in texte(pq):
            ec.append(("source", mot))
    if p.get("methode_It") and CW._methode_txt(p["methode_It"]) not in texte(pq):
        ec.append("méthode de I_t")
    # sous le nom : la norme et la série, comme l'aperçu ; pas de ligne des dimensions sous le dessin (doublon du dessin
    # coté et du groupe « Dimensions ») — retour du propriétaire, 01/12/2026
    fam = F.FAMILLES[p["famille"]]
    sous = re.search(r'<div class="bib-pq-h"><div><b>.*?</b><span>(.*?)</span>', pq, re.S)
    if not sous or texte(sous.group(1)) != f'{fam["norme"]} · série {"courante" if p["courant"] else "peu courante"}' or fam["libelle"] in html.unescape(pq):
        ec.append(("sous le nom : la norme et la série, sans le libellé de la famille", texte(sous.group(1)) if sous else None))
    if D.legende(p) in html.unescape(pq) or "bib-pq-leg" in pq:
        ec.append("la ligne des dimensions (doublon)")
    return ec


ATTENDUES = {"IPE 300": {"Wt", "y_s", "z_s"}, "UPN 200": {"Wt"}, "L 100x100x10": {"Avz", "Avy", "Wt", "Iw", "y_s", "z_s"},
             "CHS 168.3x6.3": {"y_s", "z_s", "cw_tw"}, "RHS 200x100x8": {"y_s", "z_s"}, "HEA 100": {"Wt", "y_s", "z_s"}}
pbf = {n: e for n, a in ATTENDUES.items() if (e := ecarts_fiche(n, a))}
chk("la fiche agrandie de six profilés : sous le nom la norme et la série (ni « Poutrelles IPE », ni la ligne des dimensions), toutes les "
    "propriétés présentes (formule ou définition), les ABSENTES dites avec leur raison (W_t d'un I ; A_v, I_w, y_s, z_s d'une cornière ; "
    "c_w/t_w d'un tube rond…), la méthode de I_t, les sources", not pbf, list(pbf.items())[:2])
hl = ouvrir("HL 1100 A")["pourquoi"]
chk("la remarque propre au profilé (le champ « note » du catalogue) est dite dans sa fiche : HL 1100 A, r déduit de la masse publiée",
    FICHIER["HL 1100 A"]["note"] in html.unescape(hl), FICHIER["HL 1100 A"].get("note"))
chk("la fiche dessine la section en grand avec ses cotes complètes (r₁, r₂ d'un UPN)",
    {"r1=12", "r2=6"} <= set(textes_svg(svg_de(ouvrir("UPN 200")["pourquoi"], "bib_sec"))))

# ============================================================================================ 4. les adresses d'avant, le dessin ordinaire
print("\n=== 4 · Les adresses d'avant ; le dessin du module « Catalogue des profilés »")
ANCIENNE = {"familles": "IPE,HEA,HEB", "recherche": "", "courants": "1", "tri": "Iy", "ordre": "decroissant", "colonnes": "h,b,masse,Iy,Wpl_y",
            "lignes": "100", "f1": "Iy", "min1": "8000", "max1": "", "f2": "", "min2": "", "max2": "", "f3": "", "min3": "", "max3": "",
            "filtres": "", "profil": "HEB 300"}
a = B.consulter("profils", ANCIENNE)
attendu = {**ANCIENNE, "courants": True, "lignes": 100, "min1": 8000.0, "max1": None, "min2": None, "max2": None, "min3": None, "max3": None}
chk("une adresse d'avant la refonte (familles, courants, tri, ordre, colonnes, lignes, filtre, profil) se relit telle quelle, sans message, "
    "la même ligne allumée", a["params"] == attendu and a["message"] is None and '<th class="nm cur">HEB 300</th>' in a["tableau"],
    (a["params"], a["message"]))
def lignes_corps(t: str) -> list:
    """Les lignes du corps d'un tableau de profilés : [(nom, [cellules])] — les marques ★ et la ligne « … n lignes … » ôtées."""
    corps = t.split("<tbody>", 1)[1] if "<tbody>" in t else ""
    out = []
    for attrs, li in re.findall(r"<tr([^>]*)>(.*?)</tr>", corps, re.S):
        if "saut" in attrs:
            continue
        cs = [compact(re.sub(r'<i class="mk"[^>]*>.*?</i>|<span class="cat-(?:tag|k)"[^>]*>.*?</span>', "", c))
              for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", li, re.S)]
        out.append((cs[0], cs[1:]))
    return out


Lr, rr = BP._lire_profils(ANCIENNE)
la, lc = lignes_corps(a["tableau"]), lignes_corps(CW.tableau(rr, CW._vue(rr)))
lc = [(n_, cs[1:]) for n_, cs in lc]          # (la colonne « Famille » du catalogue : masquée dans la bibliothèque, sauf demandée)
chk(f"… et son tableau est celui du module « Catalogue des profilés » pour la même recherche ({len(la)} lignes, chaque cellule ; la "
    "colonne « Famille » en moins)", la and la == lc, (la[:1], lc[:1]))
af = B.consulter("profils", {**ANCIENNE, "colonnes": "famille,h,b,masse,Iy,Wpl_y"})
Lf, rf = BP._lire_profils({**ANCIENNE, "colonnes": "famille,h,b,masse,Iy,Wpl_y"})
chk("… et, la colonne « Famille » demandée, celui du catalogue cellule pour cellule, la famille comprise",
    lignes_corps(af["tableau"]) == lignes_corps(CW.tableau(rf, CW._vue(rf))) and af["params"]["colonnes"] == "famille,h,b,masse,Iy,Wpl_y")
# prise AVANT la refonte (01/12/2026) : 837d4630… ; le 30/12/2026, api_web/traits.py écrit « 0 » où un tracé gardait « -0 » (la même
# position) : l'empreinte se prend « -0 » lu « 0 », sur la version d'avant ce rangement, qui redonne encore 837d4630… sans cela
EMPREINTE_ORDINAIRE = "48e28c06a8a38d8b861b915a1d32f4e7115484a94f32df0bdfb7a8f64cb200b8"
MOINS_ZERO = re.compile(r"(?<![\d.])-0(?![\d.])")
# (24/12/2026, le contrôle suit) quatre profilés ont changé de congé : dessinés ici avec leur ancien enregistrement, ils redonnent
# l'empreinte d'avant — leurs données ont changé, pas le dessin
with open(os.path.join(RACINE, "tests", "donnees", "profiles_avant_2026-12-24.json"), encoding="utf-8") as _f:
    AVANT = {p["nom"]: {**p, **p["dims"]} for p in json.load(_f)["profils"]
             if p["nom"] in ("HL 1000x883", "HL 1000x976", "L 75x75x6", "L 75x75x8")}


def empreinte_ordinaire() -> str:
    """(lot DH, étape 4, P11, K4.7 — le contrôle suit) l'empreinte des dessins, la DÉSIGNATION écrite mise à part : le dessin
    écrit désormais le nom par ``designation.ecrite`` (« CHS 114,3×6,3 ») — neutralisée ici, l'empreinte d'avant la
    refonte se retrouve à l'octet (rien d'autre n'a bougé) ; le contrôle suivant dit que le nom est bien écrit."""
    h = hashlib.sha256()
    vraie, D.ecrite = D.ecrite, (lambda n: n)
    try:
        for p in CAT.profils():
            p = AVANT.get(p["nom"], p)
            if p["nom"].startswith("IPE 750"):              # (leurs données changent dans ce lot : hors empreinte)
                continue
            h.update(MOINS_ZERO.sub("0", D.section("cat_section", p) + D.vignette("cat_vig", p)).encode())
        for f in CO.formes_perso():
            q = CO.calculer_perso(f, CO.dims_defaut(f))
            h.update(MOINS_ZERO.sub("0", D.section("cat_section", q) + D.vignette("cat_vig", q)).encode())
    finally:
        D.ecrite = vraie
    return h.hexdigest()


chk("le dessin ORDINAIRE (module « Catalogue des profilés », masqué) est celui d'avant la refonte, à l'octet, la désignation écrite "
    "mise à part : 1 414 profilés du catalogue et les cinq formes personnalisées, section et vignette", empreinte_ordinaire() == EMPREINTE_ORDINAIRE)
_sec = D.section("cat_section", CAT.par_nom()["CHS 114.3x6.3"])
chk("… et le dessin ÉCRIT la désignation à la française (« CHS 114,3×6,3 », son infobulle), jamais la clé « CHS 114.3x6.3 »",
    _sec.count("CHS 114,3×6,3") >= 1 and "114.3x6.3" not in _sec, _sec.count("CHS 114,3×6,3"))
CONTOUR = re.compile(r'<path d="([^"]+)" fill="#E4E9F0"')
pc = [n for n in ("HEA 100", "IPN 200", "UPN 200", "UPE 200", "L 100x100x10", "RHS 200x100x8", "CHS 168.3x6.3")
      if CONTOUR.search(D.section("t", CAT.par_nom()[n])).group(1) != CONTOUR.search(D.section("t", CAT.par_nom()[n], complet=True, k=BP.K_APERCU)).group(1)
      or len(textes_svg(D.section("t", CAT.par_nom()[n], complet=True))) < len(textes_svg(D.section("t", CAT.par_nom()[n])))]
chk("… le mode « complet » garde le contour du calcul tel quel (mêmes sommets, en mm) et n'ôte aucune cote : il en ajoute", not pc, pc)

# ============================================================================================ 5. mutations
print("\n=== 5 · Mutations")
vrai = D.section
try:
    D.section = lambda ident, p, complet=False, k=1.0: vrai(ident, p)          # le dessin sans ses cotes complètes
    pb = [n for n in ("UPN 200", "L 100x100x10", "RHS 200x100x8") if not ecarts_apercu(n)]
    chk("mutation « l'aperçu sans les cotes complètes (le dessin ordinaire) » : le contrôle des cotes rougit (r₁, r₂, r_ext…)", not pb, pb)
finally:
    D.section = vrai
vrai_abs = BP.absentes
try:
    BP.absentes = lambda p: []
    chk("mutation « les propriétés absentes tues » : le contrôle de la fiche rougit", bool(ecarts_fiche("L 100x100x10", ATTENDUES["L 100x100x10"])))
finally:
    BP.absentes = vrai_abs
vrai_tf = BP._texte_filtre
try:
    BP._texte_filtre = lambda f: f"{CW.symbole(f['cle'])} ≥ {f['min']}"
    b_ = B.consulter("profils", {"f1": "Iy", "min1": "8000"})["barre"]
    chk("mutation « un filtre posé sans son unité » : le contrôle des pastilles rougit",
        "cm⁴" not in re.search(r'<span class="bib-pose".*?</span></button></span>', b_, re.S).group(0))
finally:
    BP._texte_filtre = vrai_tf
garde = CAT.profils
try:
    autre = [dict(q) for q in garde()]
    next(q for q in autre if q["nom"] == "HEA 100")["Iz"] = 999.9
    CAT.profils = lambda: autre
    CAT.par_nom.cache_clear()
    b_ = B.consulter("profils", {"familles": "HEA", "profil": "HEA 100"})["bande"]
    chk("mutation « I_z du HEA 100 = 999,9 dans le catalogue chargé » : l'aperçu suit (il ne garde aucune copie)", "999,9" in b_.split('class="bib-pf-p"')[1])
finally:
    CAT.profils = garde
    CAT.par_nom.cache_clear()

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
