# -*- coding: utf-8 -*-
"""LES MOTS de « Section quelconque » (api_web/biblio_sections_phrases.py) : la phrase de chaque opération et le texte
de chaque cote, UNE source pour l'écran (volet Opérations, pastilles, saisie), la ligne de commande et la note PDF (R2).

1. Les NOMBRES : longueur « telle que tapée » (1 100, 10,2, 544,894, −150), changement d'unité, angle, aire signée,
   masse (3 décimales sous 100 kg/m), numéros ① ②′ ②″.
2. Les PHRASES des trois cas du cahier (§ 6) et des exemples, écrites ICI à la main (l'oracle), avec leur EFFET réel
   (+349,22 cm², −45,47 cm², « déjà vide », « −2,20 cm² · 2,20 hors matière ») ; la coupe dans la langue de l'atelier
   (« 95 du bas », « 50 jusqu'au bord ») ; la symétrie rompue (« décalage 25 ») ; le titre de la note.
3. Chaque MOT qui se touche porte la clé d'une cote NOMMÉE par le moteur, et dit la valeur de cette cote (R2 : la
   phrase et le dessin disent le même nombre).
4. Le TEXTE des cotes (« ◠ 150 · R ext 550 », « ⌐ 150 », « ×3 · 120° », « entraxe 300 », « 250 au-dessus des centres ») ;
   la scène (rdm/section_scene) reçoit un texte pour CHACUNE de ses étiquettes ; titres de saisie, puces, bornes,
   accroches, messages des liens, propositions, nombres des résultats.
5. Chaque caractère composé existe dans les polices de la note (Carlito, DejaVu Sans) : pas de carré vide dans le PDF.
6. R3 : le module ne calcule rien (ni ``math``, ni trigonométrie) ; lisible par Python 3.11 ; MUTATIONS.

    /usr/bin/python3.12 tests/test_api_web_biblio_sections_phrases.py
"""
import copy
import os
import subprocess
import sys

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mutation_source import muter  # noqa: E402
from api_web import biblio_sections_phrases as PH  # noqa: E402
from rdm import section_cotes as SC  # noqa: E402
from rdm import section_exemples as EX  # noqa: E402
from rdm import section_libre as SL  # noqa: E402
from rdm import section_scene as SS  # noqa: E402

OK, KO = [], []
F, N = " ", " "            # l'espace fine des milliers, l'espace insécable devant l'unité


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:500]}"))


def calcul(doc):
    r, m = SL.calculer_modele(doc)
    return r, m, SC.cotes(m)


def lignes(doc):
    r, m, cotes = calcul(doc)
    return PH.lignes(m.document, r, cotes)


def textes(doc):
    return [(li["texte"], li["effet"]["texte"]) for li in lignes(doc)]


def doc(objets):
    return {"version": 2, "unite": "mm", "objets": objets}


CHS, MEMB = EX.exemple("chs_entaille"), EX.exemple("trois_membrures")
PLAT = {}
for y in (89.0, 50.0, 100.0):
    d = EX.exemple("plat_perce")
    d["objets"][1]["pos"] = [y, 0.0]
    PLAT[y] = d
HEA = {"id": 1, "role": "plein", "forme": {"type": "profil", "famille": "HEA", "nom": "HEA 200"}, "pos": [0.0, 0.0]}
DEMI_HEA = doc([dict(HEA), {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": [0, 0], "angle": 0, "enleve": "gauche"},
                            "cibles": [1]}])
OBLIQUE = doc([dict(HEA), {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": [50, -95], "angle": 45, "enleve": "droite"},
                           "cibles": [1]}])

print("=== 1 · Les nombres")
chk("longueur « telle que tapée » : 1 100 (espace fine), 10,2, 544,894, −150 (moins typographique), 0",
    (PH.longueur(1100), PH.longueur(10.2), PH.longueur(544.89428), PH.longueur(-150), PH.longueur(1e-13)) == (f"1{F}100", "10,2", "544,894", "−150", "0"),
    (PH.longueur(1100), PH.longueur(10.2), PH.longueur(544.89428), PH.longueur(-150)))
chk("dans l'unité de l'affichage : 1 100 mm s'écrit 110 en cm, 1,1 en m ; 10,2 mm → 1,02 cm",
    (PH.longueur(1100, "cm"), PH.longueur(1100, "m"), PH.longueur(10.2, "cm")) == ("110", "1,1", "1,02"))
chk("angle : 90°, 22,5°, −75,84°", (PH.angle(90), PH.angle(22.5), PH.angle(-75.84)) == ("90°", "22,5°", "−75,84°"))
chk("aire signée : +349,22 cm², −45,47 cm² (moins typographique, espace insécable)",
    (PH.signe(34921.8183), PH.signe(-4547.4382)) == (f"+349,22{N}cm²", f"−45,47{N}cm²"), (PH.signe(34921.8183), PH.signe(-4547.4382)))
chk("masse : 3 décimales sous 100 kg/m (9,692), 2 au-dessus (238,44) — spec § 10.1", (PH.masse(9.69197), PH.masse(238.4389)) == ("9,692", "238,44"))
chk("numéros : ② ②′ ②″ ②‴, ⑳, (21), et la 6ᵉ copie ②·6",
    [PH.numero(2, k) for k in range(4)] + [PH.numero(20), PH.numero(21), PH.numero(2, 5)] == ["②", "②′", "②″", "②‴", "⑳", "(21)", "②·6"])
chk("jamais « −0 » : un zéro d'arrondi s'écrit 0,00", PH.nombre(-1e-12) == "0,00", PH.nombre(-1e-12))

print("\n=== 2 · Les phrases et leur effet réel (l'oracle est écrit ici)")
chk("CHS : « Tube Ø 1 100 × 10,2 · +349,22 cm² » et « Entaille 150 arc ext. à 90° · ×3 autour du centre · −45,47 cm² »",
    textes(CHS) == [(f"Tube Ø 1{F}100 × 10,2", f"+349,22{N}cm²"), ("Entaille 150 arc ext. à 90° · ×3 autour du centre", f"−45,47{N}cm²")], textes(CHS))
r, m, cotes = calcul(CHS)
chk("CHS : la ligne qui ferme le volet « = section 303,74 cm² »", PH.total(r) == f"= section 303,74{N}cm²", PH.total(r))
chk("CHS : le titre de la note, les phrases séparées d'un point-virgule",
    PH.titre(m.document, r, cotes) == f"Tube Ø 1{F}100 × 10,2 ; entaille 150 arc ext. à 90° · ×3 autour du centre", PH.titre(m.document, r, cotes))
chk("membrures : « Tube Ø 50 × 3 · symétrique, entraxe 300 » et « Tube Ø 40 × 3 · 250 au-dessus des centres ① ①′ »",
    [t for t, _ in textes(MEMB)] == ["Tube Ø 50 × 3 · symétrique, entraxe 300", "Tube Ø 40 × 3 · 250 au-dessus des centres ① ①′"], textes(MEMB))
chk("membrures : les effets +8,86 et +3,49 cm² (trois anneaux, aucune zone commune)",
    [e for _, e in textes(MEMB)] == [f"+8,86{N}cm²", f"+3,49{N}cm²"], textes(MEMB))
d = copy.deepcopy(MEMB)
d["objets"][1]["lien"]["decalage"] = 25.0
chk("symétrie rompue (décalage 25) : « … 250 au-dessus des centres ① ①′, décalage 25 » — le lien reste",
    textes(d)[1][0] == "Tube Ø 40 × 3 · 250 au-dessus des centres ① ①′, décalage 25", textes(d))
chk("plat percé (+89) : « Plat 200 × 20 », « Trou 22 × 20 à y = 89 », « Trou 22 × 20 à y = 50 »",
    textes(PLAT[89.0]) == [("Plat 200 × 20", f"+40,00{N}cm²"), ("Trou 22 × 20 à y = 89", f"−4,40{N}cm²"), ("Trou 22 × 20 à y = 50", f"−4,40{N}cm²")],
    textes(PLAT[89.0]))
li50 = lignes(PLAT[50.0])
chk("évidements confondus (+50) : le troisième dit « déjà vide » (code deja_vide) — rien n'est compté deux fois",
    (li50[2]["effet"]["texte"], li50[2]["effet"]["code"]) == ("déjà vide", "deja_vide"), li50[2]["effet"])
li100 = lignes(PLAT[100.0])
chk("évidement qui déborde (+100) : « −2,20 cm² · 2,20 hors matière » (l'aire réellement enlevée, code partiel)",
    (li100[1]["effet"]["texte"], li100[1]["effet"]["code"]) == (f"−2,20{N}cm² · 2,20 hors matière", "partiel"), li100[1]["effet"])
chk("demi-HEA 200 depuis le vide : « Coupe · 95 du bas » (la cote de référence mesure la partie GARDÉE)",
    textes(DEMI_HEA) == [("HEA 200", f"+53,83{N}cm²"), ("Coupe · 95 du bas", f"−26,92{N}cm²")], textes(DEMI_HEA))
chk("coupe oblique : « Coupe 45° · 50 jusqu'au bord » (−4,50 cm², P3)",
    textes(OBLIQUE)[1] == ("Coupe 45° · 50 jusqu'au bord", f"−4,50{N}cm²"), textes(OBLIQUE))
d = copy.deepcopy(CHS)
d["objets"][1]["forme"]["mesure"] = "corde"
chk("la largeur lue en corde : « Entaille 150 corde ext. à 90° · ×3 autour du centre »",
    textes(d)[1][0] == "Entaille 150 corde ext. à 90° · ×3 autour du centre", textes(d))
d["objets"][1]["forme"].update({"mesure": "arc", "rayon": 520.0, "flancs": "paralleles"})
chk("rayon de mesure donné et flancs parallèles : « Entaille 150 arc R 520 à 90°, flancs parallèles · ×3 … »",
    textes(d)[1][0] == "Entaille 150 arc R 520 à 90°, flancs parallèles · ×3 autour du centre", textes(d))
chk("exemples : « HEA 200 » puis « Plat 220 × 12 à z = 101 » ; « UPN 200 · symétrique, entraxe 85 »",
    [t for t, _ in textes(EX.exemple("hea_plat"))] == ["HEA 200", "Plat 220 × 12 à z = 101"]
    and [t for t, _ in textes(EX.exemple("2upn"))] == ["UPN 200 · symétrique, entraxe 85"], (textes(EX.exemple("hea_plat")), textes(EX.exemple("2upn"))))
d = doc([{"id": 1, "role": "plein", "forme": {"type": "plat", "b": 200, "h": 20}},
         {"id": 2, "role": "plein", "forme": {"type": "plat", "b": 100, "h": 20}, "pos": [300, 0]},
         {"id": 3, "role": "trou", "forme": {"type": "rond", "d": 10}, "pos": [0, 0], "cibles": [1]}])
chk("un outil qui ne vise pas toutes les pièces le dit : « Trou Ø 10 · sur ① » ; une pièce posée ailleurs : « à y = 300 »",
    [t for t, _ in textes(d)] == ["Plat 200 × 20", "Plat 100 × 20 à y = 300", "Trou Ø 10 · sur ①"], textes(d))

print("\n=== 3 · Chaque mot qui se touche est une cote nommée par le moteur, et dit sa valeur")
for nom, dd in (("CHS", CHS), ("membrures", MEMB), ("plat +89", PLAT[89.0]), ("demi-HEA", DEMI_HEA), ("oblique", OBLIQUE)):
    r, m, cotes = calcul(dd)
    par = {c["cle"]: c for c in cotes}
    mauvais = []
    for li in PH.lignes(m.document, r, cotes):
        for t, k in li["mots"]:
            if k is None:
                continue
            c = par.get(k)
            attendu = None if c is None else (str(c["valeur"]) if c["sorte"] in ("designation",) and isinstance(c["valeur"], str)
                                               else PH.angle(c["valeur"]) if c["unite"] == "°" else
                                               str(c["valeur"]) if c.get("entier") else PH.longueur(c["valeur"]))
            if attendu != t:
                mauvais.append((k, t, attendu))
    chk(f"{nom} : chaque mot à clé ↔ la valeur de sa cote ({sum(1 for li in PH.lignes(m.document, r, cotes) for _, k in li['mots'] if k)} mots)",
        not mauvais, mauvais)
r, m, cotes = calcul(CHS)
mots = PH.lignes(m.document, r, cotes)[1]["mots"]
chk("CHS : les mots touchables de l'entaille sont 2:largeur, 2:angle, 2:n (la même saisie que la cote du dessin)",
    [k for _, k in mots if k] == ["2:largeur", "2:angle", "2:n"], mots)
chk("vers_json : [{texte, cle}] pour la réponse de l'écran", PH.vers_json(mots)[1] == {"texte": "150", "cle": "2:largeur"}, PH.vers_json(mots)[:2])

print("\n=== 4 · Le texte des cotes, de la scène, de la saisie")
par = {c["cle"]: PH.texte_cote(c, m.document) for c in cotes}
chk("CHS : « Ø 1 100 × 10,2 », « ◠ 150 · R ext 550 », « 90° », « ×3 · 120° », « t 10,2 »",
    (par["1:d"], par["2:largeur"], par["2:angle"], par["2:n"], par["1:t"]) == (f"Ø 1{F}100 × 10,2", "◠ 150 · R ext 550", "90°", "×3 · 120°", "t 10,2"), par)
d = copy.deepcopy(CHS)
d["objets"][1]["forme"]["mesure"] = "corde"
r2, m2, c2 = calcul(d)
chk("en corde, la cote change de forme : « ⌐ 150 · R ext 550 »", PH.texte_cote(next(c for c in c2 if c["cle"] == "2:largeur"), m2.document) == "⌐ 150 · R ext 550")
d["objets"][1]["forme"].update({"mesure": "arc", "rayon": "moy"})
r2, m2, c2 = calcul(d)
chk("au rayon moyen : « ◠ 150 · R moy 544,9 »", PH.texte_cote(next(c for c in c2 if c["cle"] == "2:largeur"), m2.document) == "◠ 150 · R moy 544,9")
rm, mm_, cm = calcul(MEMB)
pm = {c["cle"]: PH.texte_cote(c, mm_.document) for c in cm}
chk("membrures : « entraxe 300 », « 250 au-dessus des centres », « Ø 40 × 3 », « décalage 0 » (en sélection)",
    (pm["1:entraxe"], pm["2:hauteur"], pm["2:d"], pm["2:decalage"]) == ("entraxe 300", "250 au-dessus des centres", "Ø 40 × 3", "décalage 0"), pm)
d = copy.deepcopy(MEMB)
d["objets"][1]["lien"]["hauteur"] = -250.0
rr_, mr_, cr_ = calcul(d)
chk("une hauteur négative est dite de l'autre côté : « 250 au-dessous des centres »",
    PH.texte_cote(next(c for c in cr_ if c["cle"] == "2:hauteur"), mr_.document) == "250 au-dessous des centres")
rh, mh, ch = calcul(DEMI_HEA)
ro, mo, co = calcul(OBLIQUE)
chk("coupes : « 95 du bas », « 95 du haut » (en sélection), « 50 jusqu'au bord », « 45° »",
    ([PH.texte_cote(c, mh.document) for c in ch if c["cle"] in ("2:du_bas", "2:du_haut")] == ["95 du bas", "95 du haut"]
     and [PH.texte_cote(c, mo.document) for c in co if c["objet"] == 2] == ["50 jusqu'au bord", "45°"]))
rp, mp, cp = calcul(PLAT[89.0])
pp = {c["cle"]: PH.texte_cote(c, mp.document) for c in cp}
chk("plat percé : « Plat 200 × 20 », « y = 89 », « b 22 », « h 20 »", (pp["1:b"], pp["2:y"], pp["2:b"], pp["2:h"]) == ("Plat 200 × 20", "y = 89", "b 22", "h 20"), pp)
chk("titres de saisie : « Tube · Ø », « Tube · t », « Entaille · largeur », « Tube · hauteur sur la médiatrice »",
    [PH.titre_cote(c, m.document) for c in cotes if c["cle"] in ("1:d", "1:t", "2:largeur")] == ["Tube · Ø", "Tube · t", "Entaille · largeur"]
    and PH.titre_cote(next(c for c in cm if c["cle"] == "2:hauteur"), mm_.document) == "Tube · hauteur sur la médiatrice")
chk("puces : « ◠ arc | ⌐ corde », « ext | moy | int », « radiaux | parallèles »",
    [[o["texte"] for o in g["options"]] for g in PH.options(next(c for c in cotes if c["cle"] == "2:largeur"))]
    == [["◠ arc", "⌐ corde"], ["ext", "moy", "int"], ["radiaux", "parallèles"]])
chk("bornes dites dans le pavé : « t < 550 », « largeur < 3 455,752 »",
    (PH.borne(next(c for c in cotes if c["cle"] == "1:t"), m.document), PH.borne(next(c for c in cotes if c["cle"] == "2:largeur"), m.document))
    == ("t < 550", f"largeur < 3{F}455,752"))
chk("accroches : « quadrant 90° », « quadrant int. 270° », « sur l'axe y », « médiatrice »",
    [PH.nom_accroche(a) for a in ({"type": "quadrant", "angle": 90, "cercle": "ext"}, {"type": "quadrant", "angle": 270, "cercle": "int"},
                                   {"type": "intersection", "axe": "y"}, {"type": "mediatrice"})]
    == ["quadrant 90°", "quadrant int. 270°", "sur l'axe y", "médiatrice"])
chk("« Lequel ? » nomme les objets : « Tube ① », « Entaille ② », « HEA 200 ① », « Trou ③ »",
    [PH.nom_objet(o) for o in m.document["objets"]] + [PH.nom_objet(mh.document["objets"][0]), PH.nom_objet(mp.document["objets"][2])]
    == ["Tube ①", "Entaille ②", "HEA 200 ①", "Trou ③"])
chk("propositions : « ×3 autour du centre », « Symétrique »", (PH.proposition({"type": "polaire", "n": 3}), PH.proposition({"type": "miroir"}))
    == ("×3 autour du centre", "Symétrique"))
d = doc([{"id": 1, "role": "plein", "forme": {"type": "tube", "d": 50, "t": 3}, "pos": [-150, 0]},
         {"id": 2, "role": "plein", "forme": {"type": "tube", "d": 40, "t": 3}, "pos": [0, 250],
          "lien": {"type": "mediatrice", "a": [1, 0], "b": [9, 0], "hauteur": 250}}])
rl, ml, _ = calcul(d)
chk("lien rompu (le moteur n'écrit pas de message) : « Lien de Tube ② retiré : une des deux pièces n'existe plus ; la pièce garde sa place. »",
    [PH.message(s, ml.document) for s in rl["signalements"] if s["code"] == "lien_rompu"]
    == ["Lien de Tube ② retiré : une des deux pièces n'existe plus ; la pièce garde sa place."], rl["signalements"])
d = doc([{"id": 1, "role": "plein", "forme": {"type": "tube", "d": 50, "t": 3}}, {"id": 3, "role": "plein", "forme": {"type": "tube", "d": 50, "t": 3}},
         {"id": 2, "role": "plein", "forme": {"type": "tube", "d": 40, "t": 3}, "lien": {"type": "mediatrice", "a": [1, 0], "b": [3, 0], "hauteur": 250}}])
rl, ml, _ = calcul(d)
chk("lien indéfini : « Lien de Tube ② en attente : les deux centres sont confondus ; la pièce ne bouge pas. »",
    [PH.message(s, ml.document) for s in rl["signalements"] if s["code"] == "lien_indefini"]
    == ["Lien de Tube ② en attente : les deux centres sont confondus ; la pièce ne bouge pas."])
t = PH.textes_scene(m.document, r, cotes)
chk("scène du CHS : « v haut = 544,894 », « avant : 550 · enlevée par ② », l'écart « 5,106 », les numéros ② ②′ ②″",
    (t["v:haut"], t["origine:haut"], t["ecart:haut"], t["n:2:0"], t["n:2:1"], t["n:2:2"])
    == ("v haut = 544,894", "avant : 550 · enlevée par ②", "5,106", "②", "②′", "②″"), t)
tp = PH.textes_scene(mp.document, rp, cp)
chk("scène du plat percé (+89) : la fibre droite « avant : 100 · enlevée par ② », recul 22",
    (tp["origine:droite"], tp["ecart:droite"], tp["v:droite"]) == ("avant : 100 · enlevée par ②", "22", "v droite = 97,603"), tp)
rc, mc, cc = calcul(dict(CHS, unite="cm"))
tc = PH.textes_scene(mc.document, rc, cc)
chk("scène du CHS saisi en cm : l'explication des fibres parle l'unité des cotes qu'elle côtoie — « Ø 110 × 1,02 », "
    "« v haut = 54,4894 », « avant : 55 · enlevée par ② », recul « 0,5106 »",
    (tc["1:d"], tc["v:haut"], tc["origine:haut"], tc["ecart:haut"]) == ("Ø 110 × 1,02", "v haut = 54,4894", "avant : 55 · enlevée par ②", "0,5106"), tc)
manque = []
for cle, dd in [(k, EX.exemple(k)) for k in EX.CLES] + [("plat +89", PLAT[89.0]), ("oblique", OBLIQUE), ("demi-HEA", DEMI_HEA)]:
    r_, m_, c_ = calcul(dd)
    tx = PH.textes_scene(m_.document, r_, c_)
    for note in (False, True):
        sc = SS.scene(m_, r_, c_, textes=tx, cadre=(390, 627), px=16, note=note)
        manque += [(cle, e["cle"]) for e in sc["etiquettes"] if e["cle"] not in tx]
chk("chaque étiquette de la scène (écran et note, 8 exemples et 3 cas) reçoit son texte d'ici : aucune n'est laissée au moteur",
    not manque, manque[:10])
vr = PH.resultats(r)
vm = PH.resultats(rm)
chk("résultats du CHS comme à l'écran : A 303,74 ; Iy 450 971,49 ; W haut 8 276,31 ; W bas 8 199,48 ; masse 238,44",
    (vr["A"], vr["Iy"], vr["W:haut"], vr["W:bas"], vr["masse"]) == ("303,74", f"450{F}971,49", f"8{F}276,31", f"8{F}199,48", "238,44"), vr)
chk("résultats des membrures : A 12,35 ; G 0,00 ; 70,61 ; Iy 1 594,47 ; Iz 2 023,91 ; W 79,97 / 166,77 / 115,65 ; 9,692 kg/m ; It 61,14",
    (vm["A"], vm["G"], vm["Iy"], vm["Iz"], vm["W:haut"], vm["W:bas"], vm["W:droite"], vm["masse"], vm["It"])
    == ("12,35", "0,00 ; 70,61", f"1{F}594,47", f"2{F}023,91", "79,97", "166,77", "115,65", "9,692", "61,14"), vm)

print("\n=== 5 · Chaque caractère composé existe dans les polices de la note (Carlito, DejaVu Sans)")
try:
    from ndc_pdf import fonts as FO
    FO.register_all()
except ImportError:                                     # (Python sans reportlab : le contrôle est fait sous 3.12)
    FO = None
if FO is None:
    print("     (reportlab absent : contrôle des glyphes sauté)")
else:
    tous = set()
    for dd in [EX.exemple(k) for k in EX.CLES] + list(PLAT.values()) + [DEMI_HEA, OBLIQUE]:
        r_, m_, c_ = calcul(dd)
        tous.update(PH.titre(m_.document, r_, c_))
        for li in PH.lignes(m_.document, r_, c_):
            tous.update(li["texte"] + li["effet"]["texte"])
        for v in PH.textes_scene(m_.document, r_, c_).values():
            tous.update(v)
        for c in c_:
            tous.update(PH.titre_cote(c, m_.document) + (PH.borne(c, m_.document) or ""))
            for g in PH.options(c):
                for o in g["options"]:
                    tous.update(o["texte"])
        for v in PH.resultats(r_).values():
            tous.update(v)
    absents = sorted(ch for ch in tous if ch not in " \n" and not FO.has_glyph("Carlito", ch) and not FO.has_glyph("Sym", ch))
    chk(f"{len(tous)} caractères composés, tous dans Carlito ou DejaVu Sans (◠ et non ⌒, absent des deux)", not absents, absents)
    chk("⌒ (U+2312) n'est dans aucune des deux polices : c'est pourquoi l'arc s'écrit ◠",
        not FO.has_glyph("Carlito", "⌒") and not FO.has_glyph("Sym", "⌒") and FO.has_glyph("Sym", PH.ARC))

print("\n=== 6 · R3, Python 3.11, mutations")
src = open(os.path.join(RACINE, "api_web", "biblio_sections_phrases.py"), encoding="utf-8").read()
chk("R3 : le module ne calcule rien — ni « import math », ni sin, cos, sqrt, atan, hypot",
    "import math" not in src and not any(f"{f}(" in src for f in ("sin", "cos", "sqrt", "atan2", "hypot")))
p311 = "/usr/bin/python3.11"
if os.path.exists(p311):
    res = subprocess.run([p311, "-c", "import ast, sys\nfor f in sys.argv[1:]:\n    ast.parse(open(f, encoding='utf-8').read(), f)",
                          os.path.join(RACINE, "api_web", "biblio_sections_phrases.py"), os.path.join(RACINE, "api_web", "biblio_sections_note.py")],
                         capture_output=True, text=True)
    chk("les deux modules neufs se lisent en Python 3.11 (guillemets imbriqués des f-strings…)", res.returncode == 0, res.stderr[-500:])
with muter(PH, "effet", "        if (op.get(\"deja_vide\") or 0.0) > 0.0:\n            return {\"code\": \"deja_vide\"", "        if False:\n            return {\"code\": \"deja_vide\""):
    vu = lignes(PLAT[50.0])[2]["effet"]["texte"] != "déjà vide"
chk("mutation « un trou sans effet n'est jamais dit déjà vide » : le contrôle rougit", vu)
with muter(PH, "longueur", "    return nombre(v, nd)", "    return C.nb(v, nd)"):
    vu = textes(CHS)[0][0] != f"Tube Ø 1{F}100 × 10,2"
chk("mutation « les milliers ne sont plus séparés » (1100) : le contrôle rougit", vu)
with muter(PH, "_sens_hauteur", "    s = 1.0 if h >= 0.0 else -1.0", "    s = -1.0 if h >= 0.0 else 1.0"):
    vu = textes(MEMB)[1][0] != "Tube Ø 40 × 3 · 250 au-dessus des centres ① ①′"
chk("mutation « la hauteur dite du mauvais côté » (au-dessous) : le contrôle rougit", vu)
with muter(PH, "texte_cote", "        return f\"{ARC if s == 'arc' else CORDE} {L(v)} · {rayon}\"", "        return f\"{ARC} {L(v)} · {rayon}\""):
    r2, m2, c2 = calcul(dict(CHS, objets=[CHS["objets"][0], dict(CHS["objets"][1], forme=dict(CHS["objets"][1]["forme"], mesure="corde"))]))
    vu = PH.texte_cote(next(c for c in c2 if c["cle"] == "2:largeur"), m2.document) != "⌐ 150 · R ext 550"
chk("mutation « la cote d'une corde dessinée comme un arc » : le contrôle rougit", vu)
with muter(PH, "textes_scene", "            v, avant, ecart = _fibre_txt(resultat, k, doc.get(\"unite\", \"mm\"))",
           "            v, avant, ecart = _fibre_txt(resultat, k)"):
    vu = PH.textes_scene(mc.document, rc, cc)["v:haut"] != "v haut = 54,4894"
chk("mutation « l'explication des fibres reste en mm quand la saisie est en cm » : le contrôle rougit", vu)
chk("le module est rétabli après les mutations", textes(PLAT[50.0])[2][1] == "déjà vide" and textes(CHS)[0][0] == f"Tube Ø 1{F}100 × 10,2")

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
