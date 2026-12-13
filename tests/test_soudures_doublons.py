# -*- coding: utf-8 -*-
"""Les DOUBLONS des cordons libres (constat 1 du cahier, 04/12/2026 ; ``acier/soudures/doublons.py``).

Avant (révision 8fdd7c2, chiffres relus par tests/donnees/soudures_v1/resultats_v1.json, faits avec le code d'avant) :
deux copies du segment (0 ; −100) → (0 ; +100), a 5, V_y = −250 kN donnaient 63,31 % « conforme » au lieu de 126,61 %.
Désormais un recouvrement sur la même face INTERROMPT le verdict (« à corriger », aucun taux), dit la portion commune et
calcule deux propositions (garder un seul, fusionner). Chaque attendu est écrit ICI en forme fermée (jamais lu au moteur) :
  - un segment de longueur efficace L sous V le long de son axe : τ∥ = V/(a·L), σ_c = √3·τ∥, η = σ_c/(fu/(βw·γM2)) ;
  - un arc de rayon r sous V : intégrales exactes de l'arc (A, G, J), q au point le plus chargé — pour les arcs, on
    compare surtout les LONGUEURS communes (r·Δθ) et le recouvrement lui-même.

1. le cas du cahier : un cordon 126,61 % ; deux copies → « à corriger », plus jamais 63,31 % « conforme » ; les
   propositions (garder un : 126,61 % ; fusionner : 126,61 %) ;
2. recouvrement PARTIEL (150 mm communs), ordre des points inversé, copie décalée : fusion 100,2344 % (L_eff 240) ;
3. arcs : à travers 0°/360°, sens de parcours inversé (côté retourné : la même face), recouvrement aux deux bouts ;
4. une JONCTION par un bout n'est pas un doublon (133,65 % : deux passes, chacune raccourcie de 2a — du côté sûr) ;
5. l'IDENTITÉ physique : côtés opposés → la question « deux faces ? » ; paire déclarée → admis (63,31 % est alors juste) ;
   deux pièces ou deux faces distinctes déclarées → admis ; une copie (mêmes étiquettes) reste un doublon ;
6. fusion refusée si les gorges diffèrent (sa raison) ; tronçons (portions déposées) ; éléments inactifs ignorés ;
7. l'écran et la note disent « À corriger » sans taux ; le dessin garde les cordons saisis ; le garde-corps n'en a pas ;
8. mutation : sans la détection, les deux copies reviennent à 63,31 % « conforme » — le contrôle rougit.

Lancement : python3 tests/test_soudures_doublons.py
"""
import copy
import json
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.soudures import doublons as DBL  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import schemas as SC  # noqa: E402
from api_web import soudures as S  # noqa: E402
from api_web import soudures_dessin as SD  # noqa: E402

OK, KO = [], []
FU, BW, GM2 = 360.0, 0.8, 1.25
LIM_C = FU / (BW * GM2)                              # 360 N/mm²


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def pres(a, b, rel=1e-9, ab=0.0):
    return a is not None and b is not None and abs(a - b) <= max(rel * max(abs(a), abs(b)), ab)


Z8 = {"N": 0, "Vx": 0, "Vy": 0, "Mx": 0, "My": 0, "Mz": 0}


def cas(elements, efforts, ec="directionnelle", **params):
    c = ET.nouveau_cas("C8")
    c["params"]["elements"] = copy.deepcopy(elements)
    c["params"].update(dict({"xR": 0.0, "yR": 0.0, "zR": 0.0}, **params))
    c["efforts"] = dict(Z8, **efforts)
    c["methode"]["ec"] = ec
    return c


def eta_axe(V_kN, L_eff, a=5.0):
    """L'oracle : V le long de l'axe d'un segment de longueur efficace L_eff — τ∥ seul."""
    return math.sqrt(3.0) * V_kN * 1e3 / (a * L_eff) / LIM_C


SEG = {"type": "segment", "x1": 0.0, "y1": -100.0, "x2": 0.0, "y2": 100.0, "a": 5.0, "cote": 1}
V1 = json.load(open(os.path.join(RACINE, "tests", "donnees", "soudures_v1", "resultats_v1.json"), encoding="utf-8"))["fichiers"]

# ====================================================================== 1. le cas du cahier
print("=== 1. Le cas du cahier : un cordon, deux copies ===")
r1 = ET.verifier(cas([SEG], {"Vy": -250}))
e1 = eta_axe(250, 190)
chk(f"un cordon : L_eff 190 mm, η = √3·250 000/(5·190)/360 = {100 * e1:.4f} % (126,61 %), non conforme",
    pres(r1["taux_max"], e1, 1e-12) and pres(e1, 1.266119, 1e-6) and r1["statut"] == ET.NON_CONFORME, r1["taux_max"])
avant = V1["doublon.stab"][0]
r2 = ET.verifier(cas([SEG, dict(SEG)], {"Vy": -250}))
chk(f"AVANT (code d'avant, note v1 figée) : deux copies → {100 * avant['taux_max']:.4f} % « {avant['statut']} » (la moitié : A, I, J doublés)",
    avant["statut"] == "ok" and pres(avant["taux_max"], e1 / 2, 1e-9), avant)
chk("APRÈS : deux copies → « à corriger », AUCUN taux (ni taux maximal, ni point gouvernant, ni lignes par cordon)",
    r2["statut"] == ET.A_CORRIGER and r2["taux_max"] is None and r2["gouvernant"] is None and not r2["points"] and not r2["chaines"],
    (r2["statut"], r2["taux_max"]))
d = r2["doublons"][0] if r2["doublons"] else {}
chk("la portion commune : (0 ; −100) → (0 ; +100), 200 mm, cordons 1 et 2, nature « doublon »",
    d.get("nature") == DBL.DOUBLON and pres(d.get("longueur"), 200.0, 1e-12) and d.get("elements") == [0, 1]
    and d.get("debut") == [0.0, -100.0] and d.get("fin") == [0.0, 100.0], d)
ctl = [c for c in r2["controles"] if c["famille"] == "donnees" and c["etat"] == "depasse"]
chk("le contrôle (famille « donnees », état « depasse ») en tête : « Deux cordons sur la même face : 200 mm en commun (cordon 1 et cordon 2) »",
    bool(ctl) and r2["controles"][0] is ctl[0] and ctl[0]["texte"].startswith("Deux cordons sur la même face : 200 mm en commun (cordon 1 et cordon 2)"),
    [c["texte"] for c in ctl])
chk(f"proposition « garder un seul » CALCULÉE : {100 * e1:.2f} % non conforme ; « fusionner » : la même (même tracé)",
    pres(d.get("garder_un", {}).get("taux"), e1, 1e-12) and d["garder_un"]["statut"] == ET.NON_CONFORME
    and d.get("fusion", {}).get("possible") is True and pres(d["fusion"]["taux"], e1, 1e-12), (d.get("garder_un"), d.get("fusion")))

# ====================================================================== 2. partiels, inversés, décalés
print("\n=== 2. Recouvrements partiels, ordre des points, sens de parcours ===")
dec = dict(SEG, y1=-50.0, y2=150.0)
r = ET.verifier(cas([SEG, dec], {"Vy": -250}))
d = r["doublons"][0] if r["doublons"] else {}
ef = eta_axe(250, 240)
chk(f"copie DÉCALÉE (0 ; −50) → (0 ; 150) : 150 mm communs ; garder un : 126,61 % ; fusionner (0 ; −100) → (0 ; 150), L_eff 240 : "
    f"{100 * ef:.4f} % (100,2344 %, le constat)",
    r["statut"] == ET.A_CORRIGER and pres(d.get("longueur"), 150.0, 1e-12) and pres(d["garder_un"]["taux"], e1, 1e-12)
    and pres(d["fusion"]["taux"], ef, 1e-12) and pres(ef, 1.002344, 1e-6)
    and (d["fusion"]["element"]["y1"], d["fusion"]["element"]["y2"]) == (-100.0, 150.0), d)
r = ET.verifier(cas([SEG, dict(SEG, y1=100.0, y2=-100.0, cote=-1)], {"Vy": -250}))
chk("copie INVERSÉE, la pièce gardée du même côté (côté −1 sur le sens retourné) : la même face → doublon",
    r["statut"] == ET.A_CORRIGER and r["doublons"] and r["doublons"][0]["nature"] == DBL.DOUBLON, r["doublons"])
r = ET.verifier(cas([SEG, dict(SEG, y1=150.0, y2=-50.0, cote=-1)], {"Vy": -250}))
chk("copie décalée ET inversée (ordre des points quelconque) : 150 mm communs, doublon",
    r["doublons"] and pres(r["doublons"][0]["longueur"], 150.0, 1e-12) and r["doublons"][0]["nature"] == DBL.DOUBLON, r["doublons"])
r = ET.verifier(cas([dict(SEG, x1=0.0, y1=0.0, x2=100.0, y2=100.0), dict(SEG, x1=50.0, y1=50.0, x2=150.0, y2=150.0)], {"Vy": -50}))
chk("deux segments OBLIQUES sur la même droite : 50√2 = 70,71 mm communs",
    r["doublons"] and pres(r["doublons"][0]["longueur"], 50 * math.sqrt(2.0), 1e-12), r["doublons"])
r = ET.verifier(cas([SEG, dict(SEG, x1=0.5, x2=0.5)], {"Vy": -250}))
chk("deux segments PARALLÈLES à 0,5 mm : deux tracés distincts, pas de doublon (deux vraies lignes)",
    not r["doublons"] and r["statut"] != ET.A_CORRIGER, r["doublons"])

# ====================================================================== 3. arcs
print("\n=== 3. Arcs : 0°/360°, sens inversé, deux bouts ===")
A = {"type": "arc", "xc": 0.0, "yc": 0.0, "r": 100.0, "ang1": 330.0, "ang2": 30.0, "a": 5.0, "cote": 1}
r = ET.verifier(cas([A, dict(A, ang1=-30.0, ang2=30.0)], {"Vy": -24}))
d = r["doublons"][0] if r["doublons"] else {}
chk("l'arc 330° → 30° (à travers 0°/360°) et le même saisi −30° → 30° : doublon, 60° communs = 100·π/3 = 104,72 mm, depuis 330°",
    r["statut"] == ET.A_CORRIGER and d.get("nature") == DBL.DOUBLON and pres(d.get("longueur"), 100 * math.pi / 3, 1e-12)
    and pres(d["portions"][0]["arc"]["ang1"], 330.0, 1e-9) and pres(d["portions"][0]["arc"]["balayage"], 60.0, 1e-9), d)
r = ET.verifier(cas([dict(A, ang1=0.0, ang2=180.0), dict(A, ang1=180.0, ang2=0.0, balayage=-180.0, cote=-1)], {"Vy": -24}))
chk("le même demi-cercle parcouru en sens HORAIRE (balayage −180°), sa pièce du même côté (côté −1) : doublon, 100·π mm",
    r["doublons"] and r["doublons"][0]["nature"] == DBL.DOUBLON and pres(r["doublons"][0]["longueur"], 100 * math.pi, 1e-12), r["doublons"])
r = ET.verifier(cas([dict(A, ang1=0.0, ang2=180.0), dict(A, ang1=90.0, ang2=270.0)], {"Vy": -250}))
d = r["doublons"][0] if r["doublons"] else {}
chk("0° → 180° et 90° → 270° : 90° communs (157,08 mm) ; fusion 0° → 270°, un seul arc",
    pres(d.get("longueur"), 50 * math.pi, 1e-12) and d["fusion"]["possible"] and pres(d["fusion"]["element"]["balayage"], 270.0, 1e-9)
    and pres(d["fusion"]["element"]["ang1"], 0.0, 1e-9), d)
r = ET.verifier(cas([dict(A, ang1=0.0, ang2=270.0), dict(A, ang1=180.0, ang2=450.0 - 360.0 + 360.0, balayage=270.0)], {"Vy": -250}))
d = r["doublons"][0] if r["doublons"] else {}
chk("deux grands arcs (0 → 270°, 180 → 450°) se recouvrent aux DEUX bouts : deux portions (0–90° et 180–270°), 2 × 157,08 mm ; fusion : le cercle",
    len(d.get("portions", [])) == 2 and pres(d.get("longueur"), 100 * math.pi, 1e-12) and pres(abs(d["fusion"]["element"]["balayage"]), 360.0, 1e-9), d)
r = ET.verifier(cas([dict(A, ang1=0.0, ang2=360.0), dict(A, ang1=345.0, ang2=15.0)], {"Vy": -250}))
chk("un cercle complet et un arc 345° → 15° posé dessus (invisible au taux : 38,28 % contre 38,29 %) : doublon de 30°",
    r["doublons"] and pres(r["doublons"][0]["longueur"], 100 * math.pi / 6, 1e-12) and r["statut"] == ET.A_CORRIGER, r["doublons"])
r = ET.verifier(cas([dict(A, ang1=0.0, ang2=90.0), dict(A, r=101.0, ang1=0.0, ang2=90.0)], {"Vy": -24}))
chk("deux arcs concentriques de rayons 100 et 101 : pas le même cercle, pas de doublon", not r["doublons"], r["doublons"])
r = ET.verifier(cas([dict(A, ang1=0.0, ang2=90.0), dict(A, ang1=90.0, ang2=180.0)], {"Vy": -24}))
chk("deux arcs bout à bout (0 → 90°, 90 → 180°) : une jonction, pas un doublon", not r["doublons"] and r["statut"] != ET.A_CORRIGER, r["doublons"])

# ====================================================================== 4. jonction
print("\n=== 4. Une jonction par un bout n'est pas un doublon ===")
r = ET.verifier(cas([dict(SEG, y2=0.0), dict(SEG, y1=0.0)], {"Vy": -250}))
ej = eta_axe(250, 180)
chk(f"(0 ; −100) → (0 ; 0) puis (0 ; 0) → (0 ; 100) : aucun doublon ; deux passes, chacune raccourcie de 2a : L_eff 180, "
    f"{100 * ej:.4f} % (133,65 %, du côté sûr)",
    not r["doublons"] and pres(r["taux_max"], ej, 1e-12) and pres(ej, 1.336459, 1e-6), (r["doublons"], r["taux_max"]))
r = ET.verifier(cas([dict(SEG, y2=0.0), dict(SEG, x1=0.0, y1=0.0, x2=100.0, y2=0.0)], {"Vy": -250}))
chk("une jonction en L : pas de doublon", not r["doublons"], r["doublons"])

# ====================================================================== 5. l'identité physique
print("\n=== 5. L'identité physique : faces, pièces, paire ===")
r = ET.verifier(cas([SEG, dict(SEG, cote=-1)], {"Vy": -250}))
d = r["doublons"][0] if r["doublons"] else {}
chk("deux cordons au même endroit, côtés OPPOSÉS, sans identité : la QUESTION « deux faces d'un même plat ? », verdict interrompu",
    r["statut"] == ET.A_CORRIGER and d.get("nature") == DBL.QUESTION and r["taux_max"] is None
    and "deux faces d'un même plat ?" in r["controles"][0]["texte"], d)
chk(f"… ses propositions : déclarer la paire → {100 * e1 / 2:.2f} % conforme (le double cordon porte) ; garder un → {100 * e1:.2f} %",
    pres(d.get("deux_faces", {}).get("taux"), e1 / 2, 1e-12) and d["deux_faces"]["statut"] == ET.CONFORME
    and pres(d["garder_un"]["taux"], e1, 1e-12), d)
r = ET.verifier(cas([dict(SEG, paire="âme"), dict(SEG, cote=-1, paire="âme")], {"Vy": -250}))
chk("la PAIRE déclarée (deux faces d'un plat mince) : admis — 63,31 % conforme est alors le bon résultat (deux vrais cordons)",
    r["statut"] == ET.CONFORME and pres(r["taux_max"], e1 / 2, 1e-12) and r["doublons"][0]["nature"] == DBL.ADMIS, (r["statut"], r["doublons"]))
r = ET.verifier(cas([dict(SEG, paire="âme"), dict(SEG, paire="âme")], {"Vy": -250}))
chk("une COPIE (même côté, même étiquette de paire : coller, dupliquer) reste un doublon — la paire n'admet que deux côtés opposés",
    r["statut"] == ET.A_CORRIGER and r["doublons"][0]["nature"] == DBL.DOUBLON, r["doublons"])
r = ET.verifier(cas([dict(SEG, piece="plat avant"), dict(SEG, piece="plat arrière")], {"Vy": -250}))
chk("deux PIÈCES distinctes déclarées au même tracé : admis", r["statut"] == ET.CONFORME and r["doublons"][0]["nature"] == DBL.ADMIS, r["doublons"])
r = ET.verifier(cas([dict(SEG, face="face 1"), dict(SEG, face="face 2")], {"Vy": -250}))
chk("deux FACES distinctes déclarées (les deux faces d'un bout à bout) : admis", r["statut"] == ET.CONFORME and r["doublons"][0]["nature"] == DBL.ADMIS,
    r["doublons"])
r = ET.verifier(cas([dict(SEG, piece="plat avant"), dict(SEG, piece="plat avant")], {"Vy": -250}))
chk("la MÊME pièce déclarée deux fois (une copie) : doublon", r["statut"] == ET.A_CORRIGER, r["doublons"])

# ====================================================================== 6. fusion refusée, tronçons, inactifs
print("\n=== 6. Fusion refusée, tronçons, éléments inactifs ===")
r = ET.verifier(cas([SEG, dict(SEG, a=6.0)], {"Vy": -250}))
f = r["doublons"][0]["fusion"]
chk("gorges différentes (5 et 6 mm) : fusion REFUSÉE avec sa raison ; garder un reste calculé",
    f["possible"] is False and "gorges différentes" in f["raison"] and f["taux"] is None and r["doublons"][0]["garder_un"]["taux"] is not None, f)
tr = dict(SEG, troncons={"n": 3, "l": 40.0})
r = ET.verifier(cas([tr, dict(tr, x1=0.0, y1=-100.0, x2=0.0, y2=100.0, troncons={"n": 1, "l": 40.0})], {"Vy": -50}))
chk("tronçons : 3 × 40 (aux deux bouts et au milieu) et 1 × 40 centré se recouvrent au MILIEU seulement (40 mm, les portions déposées)",
    r["doublons"] and pres(r["doublons"][0]["longueur"], 40.0, 1e-9) and "tronçons" in (r["doublons"][0]["fusion"]["raison"] or ""), r["doublons"])
r = ET.verifier(cas([dict(SEG, y1=-100.0, y2=-60.0), dict(tr, troncons={"n": 1, "l": 40.0})], {"Vy": -50}))
chk("un segment sur la portion NON soudée d'un élément à tronçon unique (centré) : pas de doublon", not r["doublons"], r["doublons"])
r = ET.verifier(cas([SEG, dict(SEG, actif=False)], {"Vy": -250}))
chk("la copie DÉSACTIVÉE (« actif » faux : ses données gardées, rien de soudé) : pas de doublon, 126,61 %",
    not r["doublons"] and pres(r["taux_max"], e1, 1e-12), (r["doublons"], r["taux_max"]))
r = ET.verifier(cas([SEG, dict(SEG), dict(SEG)], {"Vy": -250}))
chk("trois copies : trois paires (0,1), (0,2), (1,2), toutes dites", [d["elements"] for d in r["doublons"]] == [[0, 1], [0, 2], [1, 2]],
    [d["elements"] for d in r["doublons"]])
r = ET.verifier(cas([SEG, dict(SEG, r=-5.0, type="arc", xc=0.0, yc=0.0, ang1=0.0, ang2=90.0)], {"Vy": -250}))
chk("un rayon négatif : le REFUS de la géométrie passe avant la détection (calcul impossible, nommé)",
    r["statut"] == ET.IMPOSSIBLE and any("rayon" in m for m in r["messages"]), r["messages"])

# ====================================================================== 7. écran, note, dessin, garde-corps
print("\n=== 7. L'écran, la note PDF, le dessin ===")
e = S.nouvel_etat()
e["cas"][0] = cas([SEG, dict(SEG)], {"Vy": -250})
e = S.normaliser(e)
rr = S.resultat(e)
h = rr["resultat"]
# (04/12/2026, RS5 partie 1/3 — le test SUIT l'écran « phrase » : la carte unique et la vue « Assemblage » remplacent le
#  verdict et la vue « Plan de joint » d'avant ; ce qu'ils garantissent reste le même)
chk("l'écran : « À corriger », la portion commune, les propositions calculées ; aucun taux (la tête de la carte écrit « — », aucune ligne de cordon)",
    'data-statut="a_corriger"' in h and '<span class="sdr-statut">À corriger</span>' in h and "Deux cordons sur la même face : 200,0 mm en commun" in h
    and "Propositions : garder cordon 1 seul : Non conforme 126,6 %" in h and "fusionner : Non conforme 126,6 %" in h
    and re.search(r'<span class="sdr-taux"[^>]*>—</span>', h) is not None and 'data-pli="cordons"' not in h, h[:600])
chk("le résumé de la note : « À corriger », niveau « c », sans taux",
    rr["resume"]["statut"] == "À corriger" and rr["resume"]["niveau"] == "c" and rr["resume"]["taux"] is None, rr["resume"])
vue = next((v for v in rr["vues"] if v["cle"] == "assemblage"), None)
chk("le dessin (vue Assemblage) garde les cordons SAISIS (« cordon 1 », « cordon 2 », touchables) et hachure leur portion commune",
    vue is not None and 'data-sd-cordon="cordon 1"' in vue["svg"] and 'data-sd-cordon="cordon 2"' in vue["svg"] and "data-sd-doublon" in vue["svg"],
    vue["svg"][:200] if vue else None)
# (04/12/2026, vu à l'écran : les étiquettes y étaient, la soudure non — une présence n'est pas un dessin) les BANDES des
# cordons saisis se dessinent comme celles de deux cordons calculés : la même paire déclarée sur deux pièces (admise)
e_adm = S.nouvel_etat()
e_adm["cas"][0] = cas([dict(SEG, piece="plat 1"), dict(SEG, piece="plat 2")], {"Vy": -250})
vue_adm = next((v for v in S.resultat(S.normaliser(e_adm))["vues"] if v["cle"] == "assemblage"), None)
n_int, n_adm = (v["svg"].count(f'fill="{SD.ORANGE}"') if v else -1 for v in (vue, vue_adm))
chk("le dessin d'un verdict interrompu garde les BANDES des deux cordons saisis : autant que la même paire calculée (2 = 2 ; avant : 0)",
    n_int == n_adm == 2, (n_int, n_adm))
from acier.soudures import note as NT  # noqa: E402
from acier.soudures import note_calcul as NC_  # noqa: E402
calc = NT.Calcul(e, ET.cas_actif(e))
# (NA4 4/7, suit la note A3 : la raison est celle de note_calcul.raison, que la conclusion écrit — avant, NT._raison)
chk("la note PDF : sa raison (le contrôle), jamais un taux", NC_.raison(calc.res).startswith("Deux cordons sur la même face") and calc.res["taux_max"] is None,
    NC_.raison(calc.res))
from acier.garde_corps import fixation as FX  # noqa: E402
sec = {"forme": "plein_rect", "h": 60.0, "b": 12.0, "standard": False, "famille": "plat", "nom": "plat 60 x 12", "t": 12.0}
c_gc = FX.cas_soudure(sec, 0.5, 1.0, 1.0, 1000.0, {"a": 4.0}, 15.0, {"mode": "els"}, "S235")
r_gc = ET.verifier(c_gc)
chk("le garde-corps (un plat d'angle : quatre cordons du contour, jonctions aux coins) : aucun doublon", c_gc["config"] == "C8" and not r_gc["doublons"],
    r_gc.get("doublons"))

# ====================================================================== 8. mutation
print("\n=== 8. Mutation : la détection retirée ===")
vrai = DBL.detecter
DBL.detecter = lambda *a, **k: []
try:
    rm = ET.verifier(cas([SEG, dict(SEG)], {"Vy": -250}))
finally:
    DBL.detecter = vrai
chk("sans la détection, les deux copies reviennent à 63,31 % « conforme » (le défaut d'avant) : le contrôle du § 1 rougirait",
    rm["statut"] == ET.CONFORME and pres(rm["taux_max"], e1 / 2, 1e-12), (rm["statut"], rm["taux_max"]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", i)
sys.exit(1 if KO else 0)
