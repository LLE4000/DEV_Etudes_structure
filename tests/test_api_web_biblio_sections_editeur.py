# -*- coding: utf-8 -*-
"""L'ÉDITEUR de « Section quelconque » branché sur le moteur exact (api_web/biblio_sections.py et ses modules
_dessin, _resultats, _commande ; spec RS2 § 12 à § 15).

1. La RÉPONSE « editeur » (spec § 12.3) : la coque à la première réponse seulement, ``params`` = {vue, d} (un aperçu
   garde le document validé), barre, bande et sources vides ; le DOM que lisent js/sections_*.js (data-sq-*) ;
   une adresse VIDE ouvre une section vide (le choix de la première pièce) et « Note PDF » est grisée.
2. Les CHIFFRES du cahier (§ 6) lus dans le HTML des résultats et dans les cotes : CHS entaillé, trois membrures,
   Plat percé (+89 : W droite 76,98, bord à 78) ; la ligne de formule de W haut (§ 10.3).
3. Chaque MOT d'une phrase qui se touche ↔ la cote du même nom ↔ le CHEMIN du document qu'elle règle.
4. La LIGNE DE COMMANDE (§ 9.3) et sa complétion, sur les phrases.
5. L'ADRESSE aller-retour (``d`` en base64url), et les HUIT exemples (documents v2).
6. Les ANCIENNES adresses : même géométrie, l'écart dit une fois (« W droite 62,82 → 76,98 cm³ », « A 31,20 → 35,60 cm² ») ;
   l'adresse par défaut d'hier : Iy = 5 502,24 cm⁴ à la frontière exacte (5 502,47 avec les congés en segments de
   l'ancien écran : −4,3·10⁻⁵, sous le seuil « significatif » de la relecture — voulu, voir § 6).
7. La NOTE PDF : la réponse porte le fichier ; la page 1 (texte extrait) dit les nombres de l'écran.
8. Les éditions « agir » : cote dans l'unité de l'affichage, choix arc/corde, répéter (symétrique d'une pièce sur l'axe),
   détacher, supprimer ; l'aperçu ; la scène commune (les étiquettes du SVG = les textes de la note).
9. MUTATIONS : chaque contrôle-clé rougit quand on remet l'erreur.

    /usr/bin/python3.12 tests/test_api_web_biblio_sections_editeur.py
"""
import base64
import json
import os
import math
import re
import subprocess
import sys
import tempfile

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mutation_source import muter  # noqa: E402
from api_web import biblio_autres as A  # noqa: E402
from api_web import biblio_sections as BS  # noqa: E402
from api_web import biblio_sections_commande as CMD  # noqa: E402
from api_web import biblio_sections_phrases as PH  # noqa: E402
from rdm import section_cotes as SC  # noqa: E402
from rdm import section_exemples as EX  # noqa: E402
from rdm import section_libre as SL  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:240]}"))


def consulter(params):
    return A.consulter("sections", params)


def ed(params):
    return consulter(params)["editeur"]


def valeurs(html):
    """{clé : texte} des résultats : data-sq-res et la rose (data-sq-w)."""
    out = {}
    for k, v in re.findall(r'data-sq-res="([^"]+)"[^>]*>(?:<span class="sq-l">.*?</span>)<span class="sq-v">([^<]*)</span>', html):
        out[k] = v.replace(PH.FINE, " ")
    for k, v in re.findall(r'data-sq-w="([^"]+)"[^>]*>(?:<span class="sq-l">.*?</span>)<span class="sq-v">([^<]*)</span>', html):
        out[f"W:{k}"] = v.replace(PH.FINE, " ")
    return out


def d_de(cle):
    return BS.encoder(EX.exemple(cle))


# ================================================================================================ 1 · la réponse
print("=== 1 · La réponse « editeur »")
r0 = consulter({})
e0 = r0["editeur"]
chk("adresse vide : une section VIDE (aucun objet), la coque à l'état « vide »", not e0["document"]["objets"] and 'data-sq-etat="vide"' in r0["tableau"])
chk("adresse vide : le choix de la première pièce (Profilé, Tube, Plat, Rond, Contour, Exemples) est dans la coque",
    all(f'data-sq-forme="{k}"' in r0["tableau"] for k in ("profil", "tube", "plat", "rond", "contour")) and 'id="sq-formes"' in r0["tableau"])
chk("adresse vide : « Note PDF » grisée (note impossible), l'adresse ne garde pas de d vide",
    'data-sq-act="note_pdf" aria-disabled="true"' in r0["tableau"] and e0["note_possible"] is False and r0["params"] == {"vue": "calculer", "d": ""}, r0["params"])
chk("barre, bande, sources vides ; vue « calculer » ; pas d'onglets", r0["barre"] == "" and r0["bande"] == "" and r0["sources"] == "", r0["barre"][:80])
COQUE = ("[data-sq-editeur]", 'data-sq-barre', 'data-sq-outil="ajouter"', 'data-sq-outil="couper"', 'data-sq-outil="enlever"', 'data-sq-outil="repeter"',
         'data-sq-act="annuler"', 'data-sq-act="retablir"', 'data-sq-act="vue"', "svg class=\"sq-svg\" data-sq-dessin", "<g data-sq-scene>",
         "<g data-sq-apercu>", "data-sq-pastilles", 'id="sq-minibarre"', 'id="sq-suggestion"', 'id="sq-lequel"', 'id="sq-loupe"', 'id="sq-invite"',
         'id="sq-commande"', 'id="sq-saisie"', 'id="sq-resultats"', "data-sq-menu", 'pattern id="sq-hachures"')
manque = [s for s in COQUE if s.strip("[]") not in r0["tableau"]]
chk("la coque porte tout ce que lisent js/sections_*.js (ui_sections.md)", not manque, manque)
chk("les huit exemples au menu (data-sq-exemple)", all(f'data-sq-exemple="{k}"' in r0["tableau"] for k in EX.CLES))
d_chs = d_de("chs_entaille")
r1 = consulter({"d": d_chs, "suite": 1})
chk("« suite » : la coque n'est pas rendue (l'éditeur garde la sienne)", r1["tableau"] == "")
CLES_ED = ("document", "d", "apercu", "scene", "vue", "resultats", "cotes", "accroches", "suggestions", "liens", "signalements", "note_possible",
           "migration", "objets", "ouvrir", "message")
chk("la réponse « editeur » porte toutes ses clés (spec § 12.3)", all(k in r1["editeur"] for k in CLES_ED), [k for k in CLES_ED if k not in r1["editeur"]])
e1 = r1["editeur"]
chk("la scène : matière, objets (rôle), traits des cotes, numéros, G, explications cachées",
    all(x in e1["scene"] for x in ("path data-sq-matiere", 'data-sq-objet="2" data-sq-copie="2" data-sq-role="trou"', 'data-sq-cote-trait="2:largeur"',
                                    'data-sq-numero="2"', "data-sq-g", 'data-sq-expl="W:haut"', 'data-sq-fibre="haut"', 'data-sq-fibre-origine="haut"',
                                    'data-sq-v="haut"', 'data-sq-encart="haut"', 'data-sq-expl="A"', 'data-sq-expl="Iy"', 'data-sq-expl="G"')))
chk("les textes du dessin gardent leur taille à l'écran (data-sq-fixe, data-sq-ancre, data-sq-px)", e1["scene"].count("data-sq-fixe") > 10 and "data-sq-px=" in e1["scene"])
chk("aucun script ni attribut on… dans les fragments (CSP)", not re.search(r"<script|\son[a-z]+=", r1["tableau"] + e1["scene"] + e1["resultats"]))
ap = consulter({"d": d_de("trois_membrures"), "apercu": d_chs, "suite": 1})
chk("un aperçu : params.d = le document VALIDÉ, editeur.apercu vrai, aucune proposition", ap["params"]["d"] == d_chs and ap["editeur"]["apercu"] is True
    and ap["editeur"]["suggestions"] == [])

# ================================================================================================ 2 · les chiffres
print("=== 2 · Les chiffres du cahier (§ 6)")
v = valeurs(e1["resultats"])
for k, att in (("A", "303,74"), ("masse", "238,44"), ("Iy", "450 971,49"), ("Iz", "450 971,49"), ("W:haut", "8 276,31"), ("W:bas", "8 199,48"),
               ("W:droite", "8 199,48"), ("W:gauche", "8 199,48"), ("Wpl_y", "10 439,51"), ("Wpl_z", "10 632,07"), ("G", "0,00 ; 0,00")):
    chk(f"CHS entaillé : {k} = {att}", v.get(k) == att, v.get(k))
chk("CHS : le minimum de la rose est marqué (8 199,48, data-min), pas W haut",
    re.search(r'data-sq-w="bas"[^>]*data-min', e1["resultats"]) is not None and re.search(r'data-sq-w="haut"[^>]*data-min', e1["resultats"]) is None)
tpl = dict(re.findall(r'<template data-sq-formule="([^"]+)">(.*?)</template>', e1["resultats"]))
txt = lambda h: re.sub(r"<[^>]+>", "", h).replace(PH.FINE, " ")  # noqa: E731
# (relecture du 07/12/2026 : les chiffres remplacés portent leur unité — v en cm, à côté de « v haut = 544,894 » en mm ; suit)
chk("ligne de formule de W haut : « = I_y / v = 450 971,49 cm⁴ / 54,4894 cm = 8 276,31 cm³ »",
    "Iy / v = 450 971,49 cm⁴ / 54,4894 cm = 8 276,31 cm³" in txt(tpl.get("W:haut", "")).replace(PH.NBSP, " "), txt(tpl.get("W:haut", "")))
chk("ligne de formule de A : « A = 349,22 − 3 × 15,16 = 303,74 cm² »", txt(tpl.get("A", "")) == "A = 349,22 − 3 × 15,16 = 303,74 cm²", txt(tpl.get("A", "")))
lab = re.findall(r"<text[^>]*>([^<]*)</text>", re.search(r'data-sq-expl="W:haut".*?</g></g>|data-sq-expl="W:haut".*?<circle class="sq-pg"', e1["scene"]).group(0))
chk("le dessin de W haut : « v haut = 544,894 », « avant : 550 · enlevée par ② », l'écart « 5,106 »",
    {"v haut = 544,894", "avant : 550 · enlevée par ②", "5,106"} <= {x.replace(PH.FINE, " ") for x in lab}, lab)
em = ed({"d": d_de("trois_membrures")})
v = valeurs(em["resultats"])
for k, att in (("A", "12,35"), ("G", "0,00 ; 70,61"), ("Iy", "1 594,47"), ("Iz", "2 023,91"), ("W:haut", "79,97"), ("W:bas", "166,77"),
               ("W:droite", "115,65"), ("W:gauche", "115,65"), ("masse", "9,692")):
    chk(f"membrures : {k} = {att}", v.get(k) == att, v.get(k))
tm = dict(re.findall(r'<template data-sq-formule="([^"]+)">(.*?)</template>', em["resultats"]))
chk("membrures : I_y = 2 × (12,281 + 220,856) + (6,007 + 1 122,189) = 1 594,47 cm⁴ (les trois anneaux)",
    "= 2 × (12,281 + 220,856) + (6,007 + 1 122,189) = 1 594,47 cm⁴" in txt(tm.get("Iy", "")), txt(tm.get("Iy", "")))
chk("membrures : It 61,14 cm⁴ (somme des pièces disjointes) dans Détails", "61,14" in em["resultats"].replace(PH.FINE, " ") and "somme des I" in em["resultats"])
# torsion, centre et aires de cisaillement (cahier § 4 ; relecture du 07/12/2026) : chaque valeur avec sa méthode, ou « non
# calculés » UNE fois pour les grandeurs de même raison — les lignes de la note (biblio_sections_phrases.torsion)
det = lambda e: txt(re.search(r'<details data-sq-pli="details">.*?</details>', e["resultats"], re.S).group(0)).replace(PH.NBSP, " ")  # noqa: E731
dm_ = det(em)
chk("membrures, Détails : « I_w, centre et aires de cisaillement : non calculés — pièces séparées : dépend des liaisons … » (une ligne)",
    "Iw, centre et aires de cisaillement : non calculés — pièces séparées : dépend des liaisons" in dm_ and dm_.count("non calcul") == 1, dm_[-400:])
dc_ = det(e1)
chk("CHS entaillé, Détails : la raison dite UNE fois pour It, Iw, centre et aires (« tube entaillé : la paroi est coupée … »), sans la "
    "méthode qu'il faudrait ; les sources sans « (tout cours de RDM) »", "It, Iw, centre et aires de cisaillement : non calculés — tube entaillé : la paroi est coupée"
    in dc_ and dc_.count("non calcul") == 1 and "Prandtl" not in dc_ and "tout cours" not in dc_, dc_[-500:])
tube1 = {"version": 2, "objets": [{"id": 1, "role": "plein", "forme": {"type": "tube", "d": 50.0, "t": 3.0}, "pos": [0.0, 0.0]}]}
dt_ = det(ed({"d": BS.encoder(tube1), "suite": 1}))
Av = 2.0 * math.pi * (25.0 ** 2 - 22.0 ** 2) / math.pi / 100.0          # A_v = 2A/π, en cm² (A = π(R² − r²))
chk(f"tube Ø 50 × 3 seul, Détails : centre de cisaillement (0,00 ; 0,00) mm et A_v,y ; A_v,z = 2A/π = {Av:.2f} cm² avec leur méthode (EN 1993-1-1 § 6.2.6(3)(g))",
    "centre de cisaillement (0,00 ; 0,00) mm" in dt_ and f"Av,y ; Av,z {Av:.2f} ; {Av:.2f} cm²".replace(".", ",") in dt_ and "6.2.6(3)(g)" in dt_, dt_[-400:])
with muter(PH, "torsion", '    for cle in TORSION:', '    for cle in TORSION[:2]:'):
    chk("MUTATION : centre et aires de cisaillement oubliés → le contrôle rougit", "cisaillement" not in det(ed({"d": BS.encoder(tube1), "suite": 1})))
with muter(PH, "torsion", '        if valeur is None and out and out[-1]["valeur"] is None and out[-1]["raison"] == raison:', '        if False:'):
    chk("MUTATION : la même raison redite à chaque grandeur → le contrôle rougit", det(ed({"d": d_chs, "suite": 1})).count("non calcul") > 1)
# Détacher une copie symétrique : sa pose est nette (ni « 360° », ni miroir sur un tube) et sa phrase aussi
mem2 = EX.exemple("trois_membrures")
dd2, _, _ = BS.agir(mem2, {"type": "detacher", "objet": 1})
copie_ = [o for o in dd2["objets"] if o["id"] not in (1, 2)][0]
ph2 = [li["texte"] for li in BS.preparer(dd2)["lignes"]]
chk("Détacher la copie symétrique d'un tube : rot 0 (pas 360), pas de miroir ; sa phrase ne dit ni « tourné de 360° » ni « retourné »",
    copie_.get("rot") == 0.0 and not copie_.get("miroir") and not any("360" in t or "retourné" in t for t in ph2), (copie_, ph2))
from rdm import section_document as SDOC  # noqa: E402
with muter(SDOC, "detacher", "        _pose_nette(c)\n", ""):
    chk("MUTATION : la pose de la copie détachée laissée brute (rot 360, miroir) → le contrôle rougit",
        [o for o in SDOC.detacher(mem2, 1)["objets"] if o["id"] not in (1, 2)][0].get("rot") == 360.0)
tube_rot = {"version": 2, "objets": [{"id": 1, "role": "plein", "forme": {"type": "tube", "d": 50.0, "t": 3.0}, "pos": [10.0, 0.0], "rot": 360.0, "miroir": True}]}
chk("une phrase ne dit pas « tourné de 360° », ni « retourné » pour un tube", "360" not in BS.preparer(tube_rot)["lignes"][0]["texte"]
    and "retourné" not in BS.preparer(tube_rot)["lignes"][0]["texte"], BS.preparer(tube_rot)["lignes"][0]["texte"])
cm = {c["cle"]: c for c in em["cotes"]}
chk("membrures : cotes « entraxe 300 » et « 250 au-dessus des centres », au repos", cm["1:entraxe"]["texte"] == "entraxe 300" and cm["1:entraxe"]["repos"]
    and cm["2:hauteur"]["texte"] == "250 au-dessus des centres" and cm["2:hauteur"]["repos"])
pp = EX.exemple("plat_perce")
pp89 = SC.regler(pp, "2:y", 89.0)
ep = ed({"d": BS.encoder(pp89)})
v = valeurs(ep["resultats"])
chk("Plat percé +89 : A 31,20 ; W droite 76,98 (le défaut du site audité : 62,8)", v.get("A") == "31,20" and v.get("W:droite") == "76,98", v)
r89 = SL.calculer(pp89)
chk("Plat percé +89 : la fibre droite est au bord à 78 mm", abs(r89["fibres"]["droite"]["point"][0] - 78.0) < 1e-9, r89["fibres"]["droite"]["point"])

# ================================================================================================ 3 · mots ↔ cotes ↔ chemins
print("=== 3 · Chaque mot d'une phrase ↔ sa cote ↔ le chemin qu'elle règle")


def chemin_lu(doc, chemin):
    x = doc
    for k in chemin:
        x = x[k]
    return x


for cle in ("chs_entaille", "trois_membrures", "plat_perce", "demi_hea"):
    r, m = SL.calculer_modele(EX.exemple(cle))
    doc = m.document
    cotes = {c["cle"]: c for c in SC.cotes(m)}
    mauvais = []
    n_mots = 0
    for li in PH.lignes(doc, r, list(cotes.values())):
        for t, k in li["mots"]:
            if not k:
                continue
            n_mots += 1
            c = cotes.get(k)
            if c is None:
                mauvais.append(f"{k} sans cote")
                continue
            if not isinstance(c["valeur"], (int, float)) or isinstance(c["valeur"], bool) or not c.get("editable", True):
                continue
            avant = json.dumps(chemin_lu(doc, c["chemin"]))
            try:
                d2 = SC.regler(doc, k, c["valeur"] + (1 if c.get("entier") else 0.5))
                apres = json.dumps(chemin_lu(SL.calculer_modele(d2)[1].document, c["chemin"]))
            except (ValueError, KeyError, IndexError, TypeError) as e:
                mauvais.append(f"{k} : {e}")
                continue
            if apres == avant:
                mauvais.append(f"{k} ne règle pas {c['chemin']}")
    chk(f"{cle} : {n_mots} mots à clé, chacun nomme une cote qui règle son chemin", n_mots > 0 and not mauvais, mauvais)
html_ops = e1["resultats"]
chk("le volet Opérations : un bouton par mot à clé (data-sq-mot) et l'effet réel (+349,22 cm², −45,47 cm²)",
    'data-sq-mot="1:d"' in html_ops and 'data-sq-mot="2:largeur"' in html_ops and "+349,22" in html_ops and "−45,47" in html_ops)

# ================================================================================================ 4 · la ligne de commande
print("=== 4 · La ligne de commande")
vide = {"version": 2, "objets": []}
d1, _, msg = CMD.executer(vide, "tube 1100 10,2")
d2, _, msg2 = CMD.executer(d1, "entaille 150 x3")
r2 = SL.calculer(d2)
chk("« tube 1100 10,2 » puis « entaille 150 x3 » : la section du cahier (A 303,74 cm²) sans souris", msg is None and msg2 is None and abs(r2["A"] / 100 - 303.7438) < 1e-3, (msg, msg2, r2.get("A")))
for cmd, attendu in (("hea 200", "HEA 200"), ("plat 220 12", "Plat 220 × 12"), ("rond 30", "Rond Ø 30"), ("trou 22 20 y 89", "Trou 22 × 20 à y = 89")):
    dd, _, mm = CMD.executer(EX.exemple("plat_perce") if cmd.startswith("trou") else vide, cmd)
    ph = CMD._phrase(dd) if mm is None else mm
    chk(f"« {cmd} » → « {attendu} »", ph.replace(PH.FINE, " ").startswith(attendu), ph)
dd, _, mm = CMD.executer(vide, "hea 205")
chk("un profilé inconnu est refusé, la taille la plus proche proposée", mm is not None and "HEA 2" in mm and not dd["objets"], mm)
dd, _, mm = CMD.executer(vide, "n'importe quoi")
chk("une commande incomprise est dite, rien ne change", mm and "non comprise" in mm and not dd["objets"], mm)
# (24/12/2026) LA COMMANDE SE LIT MOT À MOT. Avant, les mots non lus étaient jetés : « plat 220 12 z 101 » posait le plat à z = 0. À la
# main, HEA 200 (53,83 cm² ; 3 692 cm⁴ ; h = 190) et un plat 220 × 12 (26,4 cm²) d'axe z = 101 mm : G monte de 26,4·10,1/80,23 = 3,323 cm ;
# I_y = 3 692 + 53,83·3,323² + 22·1,2³/12 + 26,4·(10,1 − 3,323)² = 3 692 + 595 + 3 + 1 212 = 5 502 cm⁴ ;
# W_haut = 5 502/(9,5 + 1,2 − 3,323) = 5 502/7,377 = 746 cm³ (avant : 3 695 cm⁴ et 389 cm³).
dh, _, mh = CMD.executer(vide, "hea 200")
dp, _, mp = CMD.executer(dh, "plat 220 12 z 101")
rp = SL.calculer(dp)
chk("« hea 200 » puis « plat 220 12 z 101 » : I_y = 5 502 cm⁴, W haut = 746 cm³ (à la main), la phrase dit « à z = 101 »",
    mh is None and mp is None and abs(rp["Iy"] / 1e4 - 5502) < 1 and abs(rp["Wel_y_haut"] / 1e3 - 746) < 0.5
    and CMD._phrase(dp).replace(PH.FINE, " ") == "Plat 220 × 12 à z = 101", (mp, rp.get("Iy"), rp.get("Wel_y_haut"), CMD._phrase(dp)))
BASE = CMD.executer(vide, "tube 1100 10,2")[0]
# (la commande, accepte-t-elle une position ?) : les sept commandes de la spécification
SEPT = (("tube 200 8", True), ("hea 200", True), ("plat 220 12", True), ("rond 30", True), ("entaille 150 x3", False), ("trou 22 20", True), ("coupe z 50", False))


def ecarts_commandes(executer) -> list:
    """Les sept commandes : la position « y … z … » lue là où elle a un sens ; un mot de trop, un nombre de trop, une cote de moins, un
    « y » ou un « z » sans nombre, « 1_0 », « inf » — un message, et le document tel quel."""
    out = []
    for c, place in SEPT:
        d0, _, m0 = executer(BASE, c)
        if m0 is not None or len(d0["objets"]) != 2:
            out.append((c, m0))
        d1_, _, m1 = executer(BASE, c + " y -12,5 z 40")
        if place and (m1 is not None or d1_["objets"][-1]["pos"] != [-12.5, 40.0]) or not place and m1 is None:
            out.append((c + " y -12,5 z 40", m1, d1_["objets"][-1].get("pos")))
        court = " ".join(c.split()[:-1])
        for faux in [c + " " + x for x in ("xx", "mm", "7 7", "z", "y abc", "z 1_0", "y inf", "z 3 z 4", "; hea 200")] + ([court] if c != "trou 22 20" and not c.startswith("entaille") else []):
            d2_, _, m2 = executer(BASE, faux)
            if m2 != f"Commande non comprise : « {faux} »" or json.dumps(d2_) != json.dumps(BASE):
                out.append((faux, m2, len(d2_["objets"])))
    return out


ec = ecarts_commandes(CMD.executer)
chk("les sept commandes : la position lue pour toutes les pièces ; un mot de trop, un nombre de trop ou de moins, un « z » sans nombre, « 1_0 », « inf » : "
    "« Commande non comprise », et le document ne change pas", not ec, ec[:4])
ec = [c for c in ("coupe y 10 z 20", "plat 220 z 101", "tube 100 z 5", "ipe 300 plat 100 10", "entaille 50 x3 45", "entaille 50 x1", "plat nan 12")
      if CMD.executer(BASE, c)[2] != f"Commande non comprise : « {c} »"]
chk("les commandes du constat (deux coupes à la fois, une position prise pour une épaisseur, deux pièces en une) sont refusées", not ec, ec)
rate, n_co = [], 0
for tete in sorted(CMD._familles()) + [k for k, _ in CMD.PROPOSITIONS]:
    for c in CMD.completer(tete, BASE):
        n_co += 1
        if CMD.executer(BASE, c["texte"])[2]:
            rate.append(c["texte"])
chk(f"chaque complétion proposée s'exécute ({n_co} textes : les modèles et des noms de toutes les familles du catalogue)", n_co > 100 and not rate, rate[:6])


def tolerante(d, t):
    """Mutation : un mot non compris est jeté, comme avant."""
    m = t.split()
    for n in range(len(m), 0, -1):
        r_ = CMD.executer(d, " ".join(m[:n]))
        if r_[2] is None:
            return r_
    return CMD.executer(d, t)


def sans_position(d, t):
    """Mutation : la position lue mais oubliée, comme avant (le plat au centre de l'âme)."""
    d_, o_, m_ = CMD.executer(d, t)
    if m_ is None and "pos" in d_["objets"][-1]:
        d_["objets"][-1]["pos"] = [0.0, 0.0]
    return d_, o_, m_


chk("mutations « les mots non compris sont jetés » et « la position est oubliée » : le contrôle des sept commandes rougit",
    len(ecarts_commandes(tolerante)) > 7 and len(ecarts_commandes(sans_position)) == 5, (len(ecarts_commandes(tolerante)), len(ecarts_commandes(sans_position))))
co = CMD.completer("tube 1100 10,2")
chk("la complétion propose la phrase entière (les mots du volet Opérations)", co and co[0]["phrase"].replace(PH.FINE, " ") == "Tube Ø 1 100 × 10,2", co)
co = CMD.completer("en")
chk("une commande commencée : les modèles qui commencent ainsi (« entaille 150 x3 » et sa phrase)", any(c["texte"] == "entaille 150 x3" and "×3 autour du centre" in c["phrase"] for c in co), co)
rc = consulter({"d": "", "agir": {"type": "completer", "texte": "tu"}})
chk("la réponse « completer » ne porte que les complétions", rc["editeur"].get("seul") == "completions" and rc["editeur"]["completions"], rc["editeur"])
rk = ed({"d": "", "suite": 1, "agir": {"type": "commande", "texte": "tube 1100 10,2"}})
chk("agir « commande » : le tube est posé à l'origine", rk["document"]["objets"] and rk["document"]["objets"][0]["forme"]["d"] == 1100.0)

# ================================================================================================ 5 · l'adresse et les exemples
print("=== 5 · L'adresse aller-retour et les huit exemples")
for cle in EX.CLES:
    e = ed({"agir": {"type": "exemple", "cle": cle}, "suite": 1})
    doc = BS.decoder(e["d"])
    e2 = ed({"d": e["d"], "suite": 1})
    chk(f"exemple « {cle} » : calculé, note possible ; son adresse se relit à l'identique", e["note_possible"] and doc == e["document"] and e2["d"] == e["d"]
        and e2["resultats"] == e["resultats"], (e["note_possible"], len(e["d"])))
chk("une adresse illisible ouvre une section vide et le dit", (lambda r: not r["editeur"]["document"]["objets"] and r["editeur"]["message"])(consulter({"d": "%%%"})))

# ================================================================================================ 6 · les anciennes adresses
print("=== 6 · Les anciennes adresses")
DEFAUT = {"n": "2", "k1": "profil", "f1": "HEA", "p1": "HEA 200", "y1": "0", "z1": "0", "k2": "plat", "b2": "220", "h2": "12", "y2": "0", "z2": "101"}
ra = consulter(DEFAUT)
v = valeurs(ra["editeur"]["resultats"])
# (relecture du 07/12/2026 : l'écart, −4,3·10⁻⁵, est sous le seuil du moteur mais il SE VOIT à l'écran — cahier § 6 « signale
#  tout écart » : la ligne brève le dit ; avant, elle se taisait — le contrôle SUIT ce changement voulu)
mg_def = (ra["editeur"]["migration"] or "").replace(PH.FINE, " ").replace(PH.NBSP, " ")
chk("l'adresse par défaut d'hier (HEA 200 + plat 220 × 12) : Iy = 5 502,24 cm⁴ à la frontière exacte (5 502,47 avant, congés en segments), et "
    "la ligne brève DIT l'écart qui se voit : « Iy 5 502,47 → 5 502,24 cm⁴ … — arcs exacts »", v.get("Iy") == "5 502,24"
    and mg_def.startswith("Section relue : Iy 5 502,47 → 5 502,24 cm⁴") and "arcs exacts" in mg_def, (v.get("Iy"), mg_def))
chk("l'ancienne adresse ouvre l'éditeur et l'adresse porte désormais d", ra["params"]["vue"] == "calculer" and ra["params"]["d"] and "n" not in ra["params"], ra["params"])
PP = {"n": "3", "k1": "plat", "b1": "200", "h1": "20", "y1": "0", "z1": "0", "k2": "plat", "b2": "22", "h2": "20", "y2": "89", "z2": "0", "v2": "1",
      "k3": "plat", "b3": "22", "h3": "20", "y3": "50", "z3": "0", "v3": "1"}
mg = ed(PP)["migration"] or ""
chk("ancien Plat percé, évidement 2 à +89 : « W droite 62,82 → 76,98 cm³ » dit une fois", "W droite 62,82 → 76,98 cm³" in mg, mg)
mg = ed(dict(PP, y2="50"))["migration"] or ""
chk("ancien Plat percé, évidements confondus : « A 31,20 → 35,60 cm² »", "A 31,20 → 35,60 cm²" in mg, mg)
with muter(BS, "_message_migration", '    if not vus:', '    vus = []\n    if not vus:'):
    chk("MUTATION : l'écart d'une ancienne adresse tu → le contrôle rougit", "W droite" not in (ed(PP)["migration"] or ""))
with muter(BS, "_message_migration", '           or PH.nombre(x["ancien"], _decimales(x)) != PH.nombre(x["nouveau"], _decimales(x))]', '           ]'):
    chk("MUTATION : seuls les écarts significatifs dits (l'écart de 4,3·10⁻⁵ qui se voit tu) → le contrôle rougit",
        consulter(DEFAUT)["editeur"]["migration"] is None)

# ================================================================================================ 7 · la note PDF
print("=== 7 · La note PDF")
rn = ed({"d": d_chs, "suite": 1, "quoi": "note_pdf"})
f = rn.get("fichier") or {}
octets = base64.b64decode(f.get("base64") or "")
chk("quoi = note_pdf : la réponse porte le fichier PDF", f.get("type") == "application/pdf" and octets[:5] == b"%PDF-" and f.get("nom", "").endswith(".pdf"), f.get("nom"))
texte_p1 = ""
with tempfile.TemporaryDirectory() as dossier:
    fichier = os.path.join(dossier, "n.pdf")
    with open(fichier, "wb") as h:
        h.write(octets)
    try:
        texte_p1 = subprocess.run(["pdftotext", "-f", "1", "-l", "1", "-layout", fichier, "-"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        texte_p1 = ""
if texte_p1:
    t1 = texte_p1.replace(PH.FINE, " ").replace(" ", " ")
    chk("page 1 : A 303,74 cm², W haut 8 276,31, la fibre 544,894, les trois autres 8 199,48 (les nombres de l'écran)",
        all(x in t1 for x in ("303,74", "8 276,31", "544,894", "8 199,48")), t1[:300])
else:
    chk("page 1 lue (pdftotext absent : contrôle par la taille)", len(octets) > 20000, len(octets))
rv = ed({"d": "", "suite": 1, "quoi": "note_pdf"})
chk("note sur une section vide : refusée, dite", not rv.get("fichier") and rv.get("message"), rv.get("message"))

# ================================================================================================ 8 · agir, unité, scène commune
print("=== 8 · Les éditions, l'unité, la scène commune")
tube = {"version": 2, "objets": [{"id": 1, "role": "plein", "forme": {"type": "tube", "d": 50.0, "t": 3.0}, "pos": [0.0, 0.0]}]}
rs_ = ed({"d": BS.encoder(tube), "suite": 1, "agir": {"type": "repeter", "objet": 1, "mode": "miroir"}})
chk("Répéter › Symétrique d'un tube SUR l'axe : la paire à cheval sur l'axe, l'entraxe s'ouvre", rs_["ouvrir"] == "1:entraxe"
    and rs_["document"]["objets"][0]["repeter"]["type"] == "miroir", (rs_["ouvrir"], rs_["document"]["objets"][0]))
r300 = ed({"d": rs_["d"], "suite": 1, "agir": {"type": "cote", "cle": "1:entraxe", "valeur": "300"}})
chk("« 300 » sur l'entraxe : les tubes à −150 et +150", abs(abs(r300["document"]["objets"][0]["pos"][0]) - 150.0) < 1e-9, r300["document"]["objets"][0]["pos"])
cm_ = BS.encoder(dict(EX.exemple("chs_entaille"), unite="cm"))
ecm = ed({"d": cm_, "suite": 1})
c = {x["cle"]: x for x in ecm["cotes"]}["2:largeur"]
chk("unité cm : la cote se saisit en cm (15), ses bornes et son aperçu aussi", c["saisie"] == "15" and c["unite"] == "cm" and abs(c["valeur"] - 15.0) < 1e-12, c)
e20 = ed({"d": cm_, "suite": 1, "agir": {"type": "cote", "cle": "2:largeur", "valeur": "20"}})
chk("unité cm : « 20 » tapé règle 200 mm", abs(e20["document"]["objets"][1]["forme"]["largeur"] - 200.0) < 1e-9, e20["document"]["objets"][1]["forme"])
with muter(BS, "agir", "                v *= f", "                v *= 1.0"):
    e20m = ed({"d": cm_, "suite": 1, "agir": {"type": "cote", "cle": "2:largeur", "valeur": "20"}})
    chk("MUTATION : la conversion de l'unité oubliée → le contrôle rougit", abs(e20m["document"]["objets"][1]["forme"]["largeur"] - 200.0) > 1.0)
ecorde = ed({"d": d_chs, "suite": 1, "agir": {"type": "choix", "cle": "2:largeur", "groupe": "mesure", "valeur": "corde"}})
chk("puce « corde » : A 303,60 cm² et la cote droite « ⌐ 150 · R ext 550 »", valeurs(ecorde["resultats"]).get("A") == "303,60"
    and any(x["texte"] == "⌐ 150 · R ext 550" for x in ecorde["cotes"]), valeurs(ecorde["resultats"]).get("A"))
mem = EX.exemple("trois_membrures")
edet = ed({"d": BS.encoder(mem), "suite": 1, "agir": {"type": "detacher", "objet": 1}})
chk("Détacher le symétrique : deux objets indépendants, le tube haut garde son lien", len(edet["document"]["objets"]) == 3
    and edet["document"]["objets"][-1].get("lien") is not None, [o["id"] for o in edet["document"]["objets"]])
esup = ed({"d": d_chs, "suite": 1, "agir": {"type": "supprimer", "objet": 1}})
chk("Supprimer le tube emporte ses entailles : section vide", not esup["document"]["objets"])
# la scène commune : les étiquettes du SVG sont les textes de la note (même document en mm)
from api_web import biblio_sections_note as NOTE  # noqa: E402
prep_n = NOTE.preparer(EX.exemple("chs_entaille"))
textes_svg = {x.replace(PH.FINE, " ") for x in re.findall(r"<text[^>]*>([^<]*)</text>", e1["scene"])}
communs = {prep_n["textes"][k].replace(PH.FINE, " ") for k in ("v:haut", "origine:haut", "G", "n:2:1")}
chk("la scène commune : les textes du dessin sont ceux de la note (v haut, avant : 550 · enlevée par ②, G, ②′)", communs <= textes_svg, communs - textes_svg)
chk("la scène commune : même géométrie (la matière du SVG a les arcs de la frontière exacte)", e1["scene"].count("A550 550") >= 3, e1["scene"].count("A550 550"))
sig = ed({"d": BS.encoder({"version": 2, "objets": [{"id": 1, "role": "plein", "forme": {"type": "plat", "b": 100.0, "h": 10.0}},
                                                    {"id": 2, "role": "trou", "forme": {"type": "rect", "b": 200.0, "h": 50.0}}]}), "suite": 1})
chk("section vide par un trou : signalée, la note impossible", not sig["note_possible"] and any(s["code"] == "section_vide" for s in sig["signalements"]), sig["signalements"])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
