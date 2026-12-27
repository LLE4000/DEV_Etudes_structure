# -*- coding: utf-8 -*-
"""L'audit du 23/12/2026, béton armé, les PRÉDALLES : pour chaque constat, l'état qui était faux, ses bornes et une
relation générale balayée sur des états tirés au sort (graines fixes). Les valeurs attendues sont calculées ICI, à la
main, sans rien reprendre des moteurs ; chaque contrôle rougit quand on retire sa correction (essayé dans une copie
détachée : le rapport du lot).

BETO-01 · prédalle, le joint sous un moment qui tend la face SUPÉRIEURE secondaire (M_x,sup, principale Y). Le bas est
  comprimé ; au joint, la peau y est coupée : d = h − h_p − y_G, A_s,req = M / (f_yd·0,9·d), h_u,min(M) + y_G ≤ h − h_p.
    h 20, h_p 6, treillis 10/10/100/100 (785,4 mm²/m), C30/37, B500, γs 1,5, c 3, jeu 1, arrondi 0,5 ; M_x,sup = 33 :
    fils X posés sur les fils Y : 3 + 1,0 + 0,5 = 4,5 cm, + 1 (jeu) = 5,5 cm = y_G ;
    pleine prédalle : d = 20 − 5,5 = 14,5 cm ; 33·10⁶ / (333,3 × 0,9 × 145) = 758,6 mm² → 96,6 % ;
    au joint :        d = 20 − 6 − 5,5 = 8,5 cm ; 33·10⁶ / (333,3 × 0,9 × 85) = 1 294,1 mm² → 164,8 % ;
    hauteur :         h_u,min = √(33·10⁶ / (12,96 × 1000 × 0,1709)) / 10 = 12,21 cm ; 12,21 + 5,5 = 17,71 > 14 cm → 126,5 %.

BETO-02 · prédalle, la couture (Ø10, direction X) et un renfort principal inférieur (3 Ø12, direction Y) qui n'est plus
  exactement posé sur la prédalle : les barres sont des cylindres, la couture est à la plus basse place où elle n'en coupe
  aucun. h 22, h_p 6, M_x,inf = 31 (785,4 mm² posés au joint) :
    automatique : renfort de 6,0 à 7,2 cm → couture 7,2 + 0,5 = 7,7 ; + 1 = 8,7 → 9,0 ; d = 13,0 ; 794,9 mm² → 101,2 % ;
    un clic ▲ :   renfort à 7,0 cm, de 6,4 à 7,6 → couture 8,1 ; 9,1 → 9,5 ; d = 12,5 ; 826,7 mm² → 105,3 % (avant : au
                  travers du renfort, 6,5 cm, d = 14,5, 712,6 mm², 90,7 %, « Conforme ») ;
    « 6,5 » tapé : de 5,9 à 7,1 → couture 7,6 ; 8,6 → 9,0 ; 101,2 % ;
    « 7,6 » tapé : de 7,0 à 8,2 : la couture passe DESSOUS, de 6,0 à 7,0 → 6,5 cm, d = 14,5, 90,7 %, conforme.

BETO-04 · prédalle, une couture SAISIE plus fine que la base qu'elle recouvre. Deux barres qui se recouvrent passent la même
  force, F = f_yd·min(A_s,couture ; A_s,base) au mètre, chacune par l'adhérence de son périmètre u = π·Ø·1000/e : il faut
  u·f_bd·l/α6 ≥ F des deux côtés. C30/37 : f_bd = 2,25·(0,7·0,3·30^(2/3))/1,5 = 3,0413 N/mm² ; α6 = 1,5 ; f_yd = 500/1,15 :
    base Ø12 tous les 150 : 754,0 mm²/m, u = 251,3 mm²/mm par mm ; couture Ø10 tous les 100 : 785,4 mm²/m ;
    F = 434,8 × 754,0 = 327,8 kN/m ; l = 1,5 × 327 822 / (251,3 × 3,0413) = 643,3 mm → 65 cm de chaque côté
      (avant : l₀ du seul Ø10, 536 mm, 55 cm, où la base ne passe que 280 kN/m, 85 %) ;
    couture Ø8 tous les 75 : 670,2 mm²/m, F = 291,4 kN/m → 571,8 mm → 60 cm (avant : 429 mm, 45 cm, 79 %) ;
    couture automatique (Ø10 tous les 100, comme la base) : 536,1 mm, 55 cm, inchangés.

    /usr/bin/python3.12 tests/test_audit2_beton.py
"""
import base64
import copy
import html
import json
import math
import os
import random
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import dalle as DL  # noqa: E402
from api_web import dalle_positions as POS  # noqa: E402
from beton.dalle import moteur as MD  # noqa: E402
from beton.predalle import moteur as MP  # noqa: E402

OK, KO = [], []
S = ["sections", 0]
CLASSES = json.load(open(os.path.join(RACINE, "beton_classes.json"), encoding="utf-8"))


def chk(nom, cond, info=""):
    """Un contrôle : ``cond`` est une fonction (ce qui lève est un échec, dit) ou une valeur."""
    try:
        bon = bool(cond() if callable(cond) else cond)
    except Exception as e:  # noqa: BLE001 — une clé absente (la correction retirée) est un contrôle rouge, pas un arrêt
        bon, info = False, f"{type(e).__name__} : {e}"
    (OK if bon else KO).append((nom, info))
    print(("OK   " if bon else "KO   ") + nom + ("" if bon else f"  | {str(info)[:300]}"))


def essai(fonction):
    """Le résultat d'une préparation, ou None si elle lève : ses contrôles rougissent, la suite continue."""
    try:
        return fonction()
    except Exception as e:  # noqa: BLE001
        print(f"     (préparation impossible : {type(e).__name__} : {e})")
        return None


def refus(f):
    """Le message du refus (ValueError), ou « » si rien n'est refusé."""
    try:
        f()
        return ""
    except ValueError as err:
        return str(err)


def proche(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def net(fragment):
    """Le texte d'un fragment HTML, comme l'œil le lit."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment)))


def note_texte(module, etat):
    """Le texte de la note PDF (pdftotext), les lignes et les espaces insécables ramenés à des espaces."""
    f = module.telecharger(copy.deepcopy(etat), "note_pdf", {"nom": "essai", "date": "24/12/2026"})
    t = subprocess.run(["pdftotext", "-layout", "-", "-"], input=base64.b64decode(f["base64"]), capture_output=True, check=True).stdout
    return re.sub(r"\s+", " ", t.decode("utf-8"))


# ====================================================================== BETO-01
def predalle(h, h_p, *saisies):
    """Une prédalle saisie comme à l'écran (api_web/dalle.modifier), direction principale Y ; chaque saisie doit passer."""
    e = DL.nouvel_etat()
    for chemin, valeur in ((["type"], "predalle"), (["h"], str(h)), (["h_pre"], C.nb(h_p)), *saisies):
        m = DL.modifier(e, chemin, valeur)
        assert m is None, (chemin, valeur, m)
    return e


def section(e):
    return DL._calculer(DL._actif(e))["sections"][0]


def verif(s, cle):
    return next((v for v in s["verifications"] if v["cle"] == cle), None)


def au_joint(e, s):
    """(A_s,req mm² sur la bande, hauteur demandée cm) de la face supérieure X au joint, À LA MAIN : le béton coulé en place
    seul — y_G lu dans la géométrie posée (l'axe de calcul de chaque couche, pondéré de sa section)."""
    d = DL._actif(e)
    b, h_c, M = float(d["b"]), d["h"] - d["h_pre"], d["sections"][0]["Mx_sup"]
    cs = s["faces"]["sup_x"]["couches"]
    yG = sum(c["As_pm"] * c["e"] for c in cs) / sum(c["As_pm"] for c in cs)
    k = CLASSES[d["beton"]]
    hu = math.sqrt(M * 1e6 / (k["alpha_b"] * b * 10 * k[f"mu_a{d['fyk']}"])) / 10
    return M * 1e6 / (d["fyk"] / d["gamma_s"] * 0.9 * max(h_c - yG, 0.1) * 10), hu + yG, h_c


print("\n=== BETO-01 · prédalle : la face supérieure secondaire vérifiée au joint, dans le béton coulé en place seul ===")
e1 = predalle(20, 6, (S + ["Mx_sup"], "33"))
s1, r1 = section(e1), DL.resultat(copy.deepcopy(e1))
t1 = net(r1["resultat"])
chk("BETO-01 · l'état du constat (h 20, h_p 6, M_x,sup = 33) : au joint d = 20 − 6 − 5,5 = 8,5 cm, A_s,req = 1 294,1 mm² pour "
    "785,4 posés : 164,8 %, NON conforme (avant : 96,6 %, « Conforme », rien au joint) ; la pleine prédalle garde ses 758,6 mm²",
    lambda: proche(s1["grandeurs"]["d_joint_sup"], 8.5) and proche(s1["grandeurs"]["As_req_joint_sup"], 33e6 / (500 / 1.5 * 0.9 * 85))
    and proche(verif(s1, "joint_sup")["taux"], 1294.1176470588234 / (math.pi * 25 * 10)) and verif(s1, "joint_sup")["etat"] == "nok"
    and s1["statut"] == "nok" and s1["gouvernant"] == "joint_sup" and s1["pleine_predalle"]["statut"] == "ok"
    and proche(s1["grandeurs"]["As_req_sup_x"], 33e6 / (500 / 1.5 * 0.9 * 145)))
chk("BETO-01 · la hauteur au joint : h_u,min + y_G = 12,21 + 5,5 = 17,71 cm pour h − h_p = 14 cm coulés : 126,5 %, et elle "
    "porte la ligne « Hauteur » (avant : 17,7 ≤ 20)",
    lambda: verif(s1, "hauteur")["face"] == "joint_sup" and verif(s1, "hauteur")["limite"] == 14.0 and verif(s1, "hauteur")["etat"] == "nok"
    and proche(verif(s1, "hauteur")["taux"], (math.sqrt(33e6 / (12.96 * 1000 * 0.1709)) / 10 + 5.5) / 14.0))
chk("BETO-01 · l'écran le dit partout : la ligne « Joint X, face supérieure » (165 %), la ligne Hauteur « > h − h_p = 14 cm », "
    "le résumé « Non conforme · joint X, face supérieure », la fenêtre de calcul « d = h − h_p − y_G = 20 − 6 − 5,5 = 8,5 cm »",
    lambda: "Joint X, face supérieure165 %As,néc = 1 294 > As = 785 mm²" in t1.replace("\u202f", " ").replace("\xa0", " ")
    and "= 17,7 cm > h − hp = 14 cm" in t1.replace("\xa0", " ")
    and r1["resume"]["statut"] == "Non conforme" and r1["resume"]["gouvernant"].endswith("joint X, face supérieure")
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : une ligne de calcul s'écrit avec ses espaces, « d = h − … = 8,5 cm »,
    #  ``commun.ligne_fx`` ; avant, ses cellules se lisaient collées. De même plus bas : BETO-02, BETO-04)
    and "d = h − hp − yG = 20 − 6 − 5,5 = 8,5 cm" in net(r1["volets"][r1["volets"].index('id="ck-s0-joint_sup"'):]).replace("\xa0", " "), t1[:400])
f1 = str(essai(lambda: r1["volets"].split('id="ck-s0-hauteur"')[1].split("<tbody>")[1].split("</tbody>")[0]))
chk("BETO-01 · la fenêtre de la hauteur : « joint sup. X » (la section n'y est pas 100 × 20 ; court, le taux tient sur une tablette) et la "
    "limite « h − h_p = 14 cm », qui ne se coupe qu'avant son signe",
    "<span>joint sup. X · hauteur insuffisante</span>" in f1 and '<td class="n">h\u00a0−\u00a0h<sub>p</sub> =\u00a014\u00a0cm</td>' in f1, f1[:600])
n1 = essai(lambda: note_texte(DL, e1))
chk("BETO-01 · la note le dit et se refait à la main : « Béton coulé en place seul : d = 20 − 6 − 5,5 = 8,5 cm », « Au joint X : 785 mm² "
    "< section d'armature requise : 1294 mm² », « Béton coulé en place : 14 cm < hauteur minimale au joint : 17,7 cm », NON VÉRIFIÉ",
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : la note sépare ses milliers, « 1 294 mm² », part E3b ; le texte relu du PDF
    #  y porte une espace ordinaire)
    lambda: all(x in n1 for x in ("Béton coulé en place seul : d = 20 − 6 − 5,5 = 8,5 cm", "Au joint X : 785 mm² < section d'armature requise : 1 294 mm²",
                                  "Béton coulé en place : 14 cm < hauteur minimale au joint : 17,7 cm", "NON VÉRIFIÉ")), n1 and n1[:300])
e1r = copy.deepcopy(e1)
m1r = DL.modifier(e1r, ["joint_rempli"], True)
s1r = section(e1r)
n1r = essai(lambda: note_texte(DL, e1r))
chk("BETO-01 · la case « Joints ≥ 40 mm, remplis » (éteinte par défaut, sa clé alors absente) rend l'épaisseur totale — 96,6 %, "
    "conforme, aucune vérification « joint_sup » — et s'écrit : fenêtre de calcul, note (à côté de la hauteur utile)",
    lambda: m1r is None and "joint_rempli" not in DL._actif(e1) and verif(s1r, "joint_sup") is None and s1r["statut"] == "ok"
    and proche(s1r["taux_max"], s1["pleine_predalle"]["taux_max"])
    and 'data-chemin="joint_rempli" data-sorte="case"' in r1["donnees"]
    and "Joints ≥ 40 mm, remplis de béton coulé en place" in net(DL.resultat(copy.deepcopy(e1r))["volets"])
    and "Hauteur utile — joints ≥ 40 mm, remplis de béton coulé en place" in n1r and "Au joint X : 785 mm² <" not in n1r)
chk("BETO-01 · la case décochée retire sa clé ; refusée sur une dalle coulée en place et pour autre chose que oui ou non ; une "
    "prédalle qui devient coulée la perd",
    lambda: DL.modifier(e1r, ["joint_rempli"], "x") and DL.modifier(DL.nouvel_etat(), ["joint_rempli"], True)
    and DL.modifier(e1r, ["type"], "coulee") is None and "joint_rempli" not in DL._actif(e1r)
    and (lambda e: DL.modifier(e, ["joint_rempli"], True) is None and DL.modifier(e, ["joint_rempli"], False) is None
         and DL._actif(e) == DL._actif(e1))(copy.deepcopy(e1)))
sans = [section(predalle(20, 6, (S + [k], "30"))) for k in ("Mx_inf", "My_inf", "My_sup")]
chk("BETO-01 · sans moment qui tende la face supérieure SECONDAIRE, rien de plus : aucune vérification « joint_sup » sous M_x,inf, "
    "M_y,inf ou M_y,sup, et la hauteur garde h pour limite",
    lambda: all(verif(s, "joint_sup") is None and verif(s, "hauteur")["limite"] == 20.0 and s["joint"]["sup"] is None for s in sans))
chk("BETO-01 · sur appui dans la direction principale, l'épaisseur totale suppose l'intervalle entre prédalles rempli : l'hypothèse "
    "est écrite (fenêtre de calcul, note) dès que M_y,sup tend cette face, et pas sinon",
    lambda: "Sur appui, intervalle entre prédalles rempli de béton" in net(DL.resultat(predalle(20, 6, (S + ["My_sup"], "20")))["volets"])
    and "Hauteur utile — sur appui, intervalle entre prédalles rempli de béton" in note_texte(DL, predalle(20, 6, (S + ["My_sup"], "20")))
    and "intervalle entre prédalles" not in net(r1["volets"]))

# la relation générale : sous M⁻, le joint EST la face supérieure d'une dalle d'épaisseur h − h_p (les mêmes armatures) ; et
# aucune prédalle dite conforme ne dépasse ce que le recalcul à la main demande au joint
rnd = random.Random(20261223)
TREILLIS = ("8/8/150/150", "10/10/150/150", "10/10/100/100", "12/12/150/150", "12/12/100/100")
ecarts, tort, n_nok, monte = [], [], 0, []
for _ in range(400):
    h, h_p, M = rnd.choice((16, 18, 20, 22, 25, 28)), rnd.choice((4, 5, 6, 6.5, 7, 8)), round(rnd.uniform(2, 45), 1)
    sup = [(S + ["nappes", "sup", "treillis"], rnd.choice(TREILLIS)), (S + ["Mx_sup"], C.nb(M)), (S + ["Mx_inf"], C.nb(round(rnd.uniform(0, 12), 1)))]
    if rnd.random() < 0.3:
        sup.append((S + ["faces", "sup_x", "couches", "+"], "1"))
    e = predalle(h, h_p, *sup)
    s = section(e)
    req, h_min, h_c = au_joint(e, s)
    v = verif(s, "joint_sup")
    if v is None or not proche(s["grandeurs"].get("As_req_joint_sup", -1), req) or not proche(s["grandeurs"].get("h_min_joint_sup", -1), h_min):
        ecarts.append((h, h_p, M, req, s["grandeurs"].get("As_req_joint_sup")))
    n_nok += s["statut"] == "nok"
    if s["statut"] == "ok" and (req > s["grandeurs"]["As_sup_x"] + 1e-9 or h_min > h_c + 1e-9):
        tort.append((h, h_p, M, s["taux_max"]))
    if isinstance(h_p, int) and h - h_p >= 5 and v:
        # la même face supérieure, dans une dalle coulée d'épaisseur h − h_p : la même section d'acier, la même hauteur
        d = {k: x for k, x in POS.pour_moteur(DL._actif(e)).items() if k not in ("h_pre", "pas_couture", "joint_rempli")}
        d.update(h=h - h_p, sections=[{k: x for k, x in dict(d["sections"][0], Mx_inf=0.0).items() if k != "couture"}])
        g = MD.verifier(d)["sections"][0]["grandeurs"]
        if not (proche(g["As_req_sup_x"], s["grandeurs"]["As_req_joint_sup"]) and proche(g["h_min"], s["grandeurs"]["h_min_joint_sup"])):
            ecarts.append(("dalle", h, h_p, M, g["As_req_sup_x"]))
chk(f"BETO-01 · 400 prédalles tirées au sort : la face supérieure au joint demande ce que le recalcul à la main demande, et ce qu'une "
    f"dalle d'épaisseur h − h_p demanderait ({n_nok} non conformes)", not ecarts and 50 < n_nok < 390, ecarts[:3])
chk("BETO-01 · aucune des 400 n'est dite conforme quand le joint ne tient pas (avant : 189 sur 400 conformes ne tenaient pas)", not tort, tort[:3])
for h in (18, 20, 25):
    t_ = [verif(section(predalle(h, h_p, (S + ["Mx_sup"], "15"))), "joint_sup") for h_p in (3, 4, 5, 6, 7, 8)]
    monte.append(all(v is not None for v in t_) and all(a["taux"] <= b["taux"] + 1e-12 for a, b in zip(t_, t_[1:])))
chk("BETO-01 · monotonie : à h égal, une peau plus épaisse ne détend jamais le joint sous M⁻ (h 18, 20, 25 ; h_p de 3 à 8)", all(monte), monte)
etoiles = []
for M in (12, 18, 24, 30):
    e = predalle(22, 6, (S + ["Mx_sup"], str(M)), (S + ["nappes", "sup", "mode"], "barres"))
    opt = next((c for c in POS.candidats_base(DL._actif(e), 0, "sup_x", ("barres",)) if c["optimal"]), None)
    if opt:
        DL.choisir_section(e, "sup_x-0", opt["nom"])
        etoiles.append((M, opt["nom"], verif(section(e), "joint_sup")))
chk("BETO-01 · le sélecteur de la face supérieure secondaire compte le joint : l'armature proposée (★) y tient aussi",
    lambda: len(etoiles) >= 3 and all(v["etat"] == "ok" for _, _, v in etoiles), [(a, b, v and round(v["taux"], 3)) for a, b, v in etoiles])
chk("BETO-01 · une dalle coulée en place n'a ni joint ni « joint_sup » : ses vérifications sont celles d'avant",
    lambda: [v["cle"] for v in section((lambda e: DL.modifier(e, S + ["Mx_sup"], "33") or e)(DL.nouvel_etat()))["verifications"]]
    == ["hauteur", "inf_y", "inf_x", "sup_y", "sup_x"])
chk("BETO-01 · le moteur seul : « joint_rempli » contrôlée (vrai ou faux), vrai gardé, faux et null absents de la prédalle relue",
    lambda: "joint_rempli" not in MP.normaliser({"joint_rempli": False}) and "joint_rempli" not in MP.normaliser({"joint_rempli": None})
    and MP.normaliser({"joint_rempli": True})["joint_rempli"] is True
    and all(refus(lambda x=x: MP.normaliser({"joint_rempli": x})) for x in ("oui", 1, 0)))


# ====================================================================== BETO-02
print("\n=== BETO-02 · prédalle : la couture posée sur le renfort principal, où qu'il soit ===")
R2 = S + ["faces", "inf_y", "couches", 1]
BASE2 = ((S + ["Mx_inf"], "31"), (S + ["My_inf"], "30"), (S + ["faces", "inf_y", "couches", "+"], "1"))


def bandes(s, face, principale):
    """[(dessous, dessus), …] (cm, depuis le dessous) des barres d'une face principale, aux positions réelles."""
    return [(c["e_reel"] - c["d"] / 20.0, c["e_reel"] + c["d"] / 20.0) for c in s["faces"][f"{face}_{principale}"]["couches"]]


def place_libre(s, h_p, principale="y"):
    """La plus basse place de la couture, À LA MAIN : sur la prédalle ou au contact du dessus d'une barre principale — la
    première de ces places où elle ne coupe aucune barre."""
    r = s["joint"]["couture"]["d"] / 20.0
    bs = bandes(s, "inf", principale)
    return min(y for y in [h_p + r] + [haut + r for _, haut in bs if haut > h_p]
               if all(y - r >= haut - 1e-9 or y + r <= bas + 1e-9 for bas, haut in bs))


def releve(e):
    s = section(e)
    j = s["joint"]
    return round(j["couture"]["e_reel"], 6), round(j["d"], 6), j["As_req"], j["etat"], s["statut"]


e2 = predalle(22, 6, *BASE2)
auto2 = releve(e2)
DL.modifier(e2, R2 + ["deplacer"], "1")
clic2, dist2 = releve(e2), DL._actif(e2)["sections"][0]["faces"]["inf_y"]["couches"][1]["dist"]
t2 = net(DL.resultat(copy.deepcopy(e2))["volets"]).replace("\xa0", " ")
saisi65, saisi76 = (releve(predalle(22, 6, *BASE2, (R2 + ["dist"], v))) for v in ("6,5", "7,6"))
As2 = math.pi * 25 * 10
req2 = lambda d: 31e6 / (500 / 1.5 * 0.9 * d)          # noqa: E731
chk("BETO-02 · l'état du constat : renfort automatique, couture à 7,7 cm (101,2 %) ; un clic ▲ (renfort à 7,0 cm), couture à 8,1 cm, "
    "d = 12,5 cm, 826,7 mm², 105,3 %, NON conforme (avant : 6,5 cm, au travers du renfort, 90,7 %, « Conforme »)",
    auto2[:2] == (7.7, 13.0) and proche(auto2[2], req2(130)) and auto2[3:] == ("nok", "nok") and dist2 == 7.0
    and clic2[:2] == (8.1, 12.5) and proche(clic2[2], req2(125)) and clic2[2] / As2 > 1.05 and clic2[3:] == ("nok", "nok"), (auto2, clic2))
chk("BETO-02 · les bornes : « 6,5 » tapé au lieu de l'automatique 6,6 — couture à 7,6 cm, 101,2 % ; « 7,6 » — le renfort est assez "
    "haut, la couture passe dessous, sur la prédalle : 6,5 cm, 90,7 %, conforme",
    saisi65[:2] == (7.6, 13.0) and saisi65[3] == "nok" and saisi76[:2] == (6.5, 14.5) and proche(saisi76[2], req2(145)) and saisi76[3] == "ok",
    (saisi65, saisi76))
chk("BETO-02 · la fenêtre de calcul dit la pose, terme à terme : « posé + ØY/2 + Ø/2 + jeu = 7 + 0,6 + 0,5 + 1 = 9,1 → 9,5 cm · barres de "
    "couture, sur le renfort Y »", "posé + ØY/2 + Ø/2 + jeu = 7 + 0,6 + 0,5 + 1 = 9,1 → 9,5 cm · barres de couture, sur le renfort Y" in t2,
    t2[t2.find("barres de couture, sur") - 120:][:200])
chk("BETO-02 · la note la dit aussi : « Barres de couture Ø10/100 sur le renfort Y, 2 × 55 cm : d = 22 − 9,5 = 12,5 cm »",
    lambda: "Barres de couture Ø10/100 sur le renfort Y, 2 × 55 cm : d = 22 − 9,5 = 12,5 cm" in note_texte(DL, e2))
miroir = lambda: releve(predalle(22, 6, (["dir_principale"], "X"), (S + ["My_inf"], "31"), (S + ["Mx_inf"], "30"),          # noqa: E731
                                 (S + ["faces", "inf_x", "couches", "+"], "1"), (S + ["faces", "inf_x", "couches", 1, "deplacer"], "1")))
chk("BETO-02 · direction principale X (l'image miroir) et note relue d'un fichier : les mêmes valeurs",
    lambda: miroir() == clic2 and releve(DL.normaliser(json.loads(json.dumps(e2)))) == clic2, clic2)
rnd = random.Random(515)
coupees, hautes, dites, n = [], [], 0, 0
while n < 400:
    h, h_p = rnd.choice((18, 20, 22, 25, 30)), rnd.choice((3, 5, 6, 7, 8))
    e = predalle(h, h_p, (S + ["Mx_inf"], C.nb(round(rnd.uniform(5, 45), 1))), (S + ["faces", "inf_y", "couches", "+"], "1"),
                 (R2 + ["type"], rnd.choice(("n_barres", "barres"))), (R2 + ["d"], str(rnd.choice((8, 10, 12, 16, 20)))),
                 (S + ["couture", "d"], str(rnd.choice((8, 10, 12, 16)))))
    if rnd.random() < 0.4:                                            # un second renfort principal
        assert DL.modifier(e, S + ["faces", "inf_y", "couches", "+"], "1") is None
        DL.modifier(e, S + ["faces", "inf_y", "couches", 2, "dist"], C.nb(round(h_p + rnd.uniform(0.5, 4), 1)))
    auto = section(e)["faces"]["inf_y"]["couches"][1]["e_reel"]
    x = rnd.random()
    if x < 0.4 and any(DL.modifier(e, R2 + ["deplacer"], "1") for _ in range(rnd.choice((1, 2, 3)))):
        continue
    if x >= 0.4 and DL.modifier(e, R2 + ["dist"], C.nb(round(auto + rnd.uniform(-0.6, 2.5), 1))):
        continue
    n += 1
    s = section(e)
    c0 = s["joint"]["couture"]
    y, r = c0["e_reel"], c0["d"] / 20.0
    if any(y - r < haut - 1e-6 and y + r > bas + 1e-6 for bas, haut in bandes(s, "inf", "y")):
        coupees.append((h, h_p, y))
    if not proche(y, place_libre(s, h_p)):
        hautes.append((h, h_p, y, place_libre(s, h_p)))
    dites += any(a["code"] == "couture_croise_inferieure" for a in DL._calculer(DL._actif(e))["avertissements"])
chk("BETO-02 · 400 prédalles tirées au sort (un ou deux renforts principaux, automatiques, montés, descendus ou saisis ; couture Ø8 à Ø16 ; "
    "peaux de 3 à 8 cm) : aucune barre principale ne coupe la couture (avant : 161 sur 400), et elle est à la plus basse place libre",
    not coupees and not hautes and not dites, (coupees[:2], hautes[:2], dites))
e2h = predalle(14, 6, (S + ["faces", "inf_y", "couches", "+"], "1"), (S + ["couture", "d"], "16"), (S + ["couture", "esp"], "150"))
pas2 = [DL.modifier(e2h, R2 + ["deplacer"], "1") for _ in range(3)]
chk("BETO-02 · les flèches voient la couture, qui suit son renfort : h 14, h_p 6, couture Ø16 — deux pas ▲ admis, le troisième, qui la "
    "pousserait de 8,6 à 10,2 cm dans les fils Y du dessus (10 à 11 cm), refusé avec sa raison",
    pas2[:2] == [None, None] and pas2[2] is not None and "les barres de couture croiseraient les fils Y du treillis de l'armature supérieure" in pas2[2]
    and releve(e2h)[0] == 8.9, pas2)


# ====================================================================== BETO-04
print("\n=== BETO-04 · prédalle : la couture assez longue pour la base qu'elle recouvre aussi ===")
F_YD, ALPHA6 = 500 / 1.15, 1.5


def f_bd(fck):
    return 2.25 * 0.7 * 0.3 * fck ** (2 / 3) / 1.5


def barres_m(d, e):
    """(A_s mm²/m, périmètre mm²/mm par mètre) de barres Ø d tous les e mm."""
    return math.pi * d ** 2 / 4 * 1000 / e, math.pi * d * 1000 / e


def longueur4(base, couture=None):
    """(l₀ mm, le côté cm, l'état) de la prédalle h 22, h_p 6, M_x,inf = 20, au treillis ``base`` et à la couture (Ø, e) saisie."""
    e = predalle(22, 6, (S + ["Mx_inf"], "20"), (S + ["nappes", "inf", "treillis"], base),
                 *(((S + ["couture", "d"], str(couture[0])), (S + ["couture", "esp"], str(couture[1]))) if couture else ()))
    lg = section(e)["joint"]["longueur"]
    return lg["l0"], lg["cote"], e


e4 = {k: longueur4("12/12/150/150", k) for k in ((10, 100), (8, 75))}
auto4 = longueur4("10/10/100/100")
chk("BETO-04 · l'état du constat, base 12/12/150/150 : couture Ø10/100, l₀ = 643,3 mm, 65 cm de chaque côté (avant : 536, 55) ; Ø8/75, 571,8 mm, 60 cm "
    "(avant : 429, 45) ; la couture automatique garde ses 536,1 mm et 55 cm",
    proche(e4[(10, 100)][0], 1.5 * 12 / 4 * F_YD / f_bd(30)) and e4[(10, 100)][1] == 65 and proche(e4[(8, 75)][0], 1.5 * 12 / 4 * F_YD * (64 / 75) / (144 / 150) / f_bd(30))
    and e4[(8, 75)][1] == 60 and proche(auto4[0], 1.5 * 10 / 4 * F_YD / f_bd(30)) and auto4[1] == 55, [v[:2] for v in (*e4.values(), auto4)])
r4 = DL.resultat(copy.deepcopy(e4[(8, 75)][2]))
v4 = net(r4["volets"]).replace("\xa0", " ").replace("\u202f", " ")
chk("BETO-04 · l'écran le dit et se refait à la main : « 2 × 60 cm · l0 = 572 mm (base Ø12) », « σsd = fyd·As,couture / As,base = 434,8 × 670 / 754 », "
    "« 12 / 4 × 386,5 / 3,0413 = 381 mm · base Ø12 » ; la note : « 2 × 60 cm (base Ø12) »",
    lambda: "2 × 60 cm · l0 = 572 mm (base Ø12)" in net(r4["donnees"]).replace("\xa0", " ") and "434,8 × 670 / 754 = 386,47 N/mm²" in v4
    and "12 / 4 × 386,5 / 3,0413 = 381 mm · base Ø12" in v4 and "2 × 60 cm (base Ø12)" in note_texte(DL, e4[(8, 75)][2])
    and "(base Ø" not in net(DL.resultat(copy.deepcopy(auto4[2]))["donnees"]), v4[v4.find("3,0413") - 200:][:320])
court4, long4, n4, n_base = [], [], 0, 0
for base in ("8/8/150/150", "10/10/100/100", "10/10/150/150", "12/12/100/100", "12/12/150/150"):
    d_b, e_b = float(base.split("/")[0]), float(base.split("/")[2])
    m4 = POS.pour_moteur(DL._actif(longueur4(base)[2]))
    for classe, fck in (("C25/30", 25), ("C30/37", 30), ("C35/45", 35)):
        for d_c in (8, 10, 12, 16):
            for e_c in (75, 100, 125, 150, 200):
                p = copy.deepcopy(m4)
                p["beton"], p["sections"][0]["couture"] = classe, {"d": d_c, "esp": e_c}
                lg = MP.verifier(p)["sections"][0]["joint"]["longueur"]
                (A_c, u_c), (A_b, u_b) = barres_m(d_c, e_c), barres_m(d_b, e_b)
                F = F_YD * min(A_c, A_b)
                n4 += 1
                n_base += lg["barre"] == "base"
                if min(u_c, u_b) * f_bd(fck) * lg["cote"] * 10 / ALPHA6 < F * (1 - 1e-9):
                    court4.append((base, classe, d_c, e_c, lg["cote"]))
                # au plus juste : la couture à f_yd, la base à la force commune, et leurs minimums (15 Ø, 200 mm)
                besoin = max(ALPHA6 * F_YD * A_c / (u_c * f_bd(fck)), ALPHA6 * F / (u_b * f_bd(fck)) if d_b > d_c else 0, 15 * max(d_c, d_b if lg["barre"] == "base" else 0), 200)
                if not proche(lg["l0"], besoin):
                    long4.append((base, classe, d_c, e_c, lg["l0"], besoin))
chk(f"BETO-04 · {n4} coutures saisies (Ø8 à Ø16 tous les 75 à 200 mm sur cinq bases, trois bétons ; la base commande dans {n_base}) : la longueur passe la force "
    "commune par l'adhérence de CHACUNE des deux barres (avant : 12 % trop courtes, jusqu'à 27 %), et pas plus", not court4 and not long4 and n_base > 15, (court4[:2], long4[:2]))


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
