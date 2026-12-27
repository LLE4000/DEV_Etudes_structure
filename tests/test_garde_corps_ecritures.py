# -*- coding: utf-8 -*-
"""Les ÉCRITURES du garde-corps (lot DH, étape 4, P9 — décision du bureau du 19/12/2026) : chaque correction a sa section,
sur un état provoqué, l'ANCIEN et le NOUVEAU texte dans l'intitulé du contrôle ; chaque contrôle lit ce que l'œil lit — le
texte visible de l'écran (résultat, fenêtres de calcul, dessins, données) et le texte de la note PDF — et rougit si on
retire sa correction (mutations jouées dans une copie, rapport de la part P9).

1. K4.4/K5.3b — LA SAISIE RELUE TELLE QUE SAISIE : une dimension, une charge, une résistance d'ancrage, une flèche admise
   s'écrivent comme tapées (« 10,5 », « 110,125 », « 0,625 »), jamais au point (« 10.5 ») ni arrondies (« 11 », « 110,1 »,
   « 0,63 ») ; les substitutions passent les décimales de la saisie (H = 1100,5, E = 210000,125, x = 100,125) ; une LIMITE
   saisie s'écrit comme saisie (N_Rd 9,125 en Eurocode, 10,25 mm) ; les cotes des dessins par le texte déjà écrit.
2. Reliquat 18 — les longueurs saisies en mm, écrites en m par la règle des mètres (« 0,905 m », pas « 0,91 m »).
3. Reliquat 30 — une grandeur, une écriture : les efforts calculés par l'écrivain de la vue des soudures (« V = 0,675 kN »
   dans la ligne d'efforts ET dans la vue de la soudure).
4. Les messages : la pince par f_ecart (« 16,79 mm < 16,8 mm », jamais « 16,8 < 16,8 ») ; jamais « −0 » ; « L/0,999 ».

    /usr/bin/python3.12 tests/test_garde_corps_ecritures.py
"""
import html
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import note as NT  # noqa: E402
from acier.garde_corps import schemas as SC  # noqa: E402
from api_web import garde_corps as G  # noqa: E402

OK, KO = [], []
INFOS = {"nom_projet": "Essai", "partie": "GC", "indice": "A", "date": "19/12/2026"}


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not cond else ""))


def etat(*pas):
    """L'état du site après des saisies tapées en français (« 10,5 ») : (chemin « a/b/c », valeur)."""
    e = G.nouvel_etat()
    for ch, v in pas:
        m = G.modifier(e, ch.split("/"), v)
        assert m is None, (ch, v, m)
    return G.normaliser(e)


def _visible(h: str) -> str:
    t = re.sub(r"<(style|script|title)\b[^>]*>.*?</\1\s*>", " ", h or "", flags=re.S | re.I)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", t)).split())


def ecran(e) -> dict:
    """Le texte visible de l'écran, par surface : résultat, fenêtres de calcul, dessins (titres et en-têtes compris),
    données."""
    r = G.resultat(e)
    return {"resultat": _visible(r["resultat"]), "volets": _visible(r["volets"]), "donnees": _visible(r["donnees"]),
            "vues": _visible(" ".join(v["svg"] + " " + v["entete"] for v in r["vues"]))}


def dessins_note(e) -> str:
    """Le texte des dessins du MOTEUR (acier/garde_corps/schemas.py), ceux que la note PDF imprime. (25/12/2026 — la suite SUIT : l'écran a
    désormais SES dessins, où l'on règle — api_web/garde_corps_dessin.py, des pastilles « e 110,125 », « t_p 10,5 » ; ceux du moteur, avec
    leurs titres et leurs lignes d'efforts, ne se lisent plus que dans la note. Les deux surfaces sont contrôlées, chacune pour ce qu'elle écrit.)"""
    res = ET.verifier(G._cas(e))
    return _visible(" ".join(SC.svg(d, f"gc_{k}") for k, _, d in SC.vues(res)))


def note(e) -> list:
    """Le texte de chaque page de la note PDF, les blancs regroupés (une espace fine se lit comme une espace)."""
    pdf = NT.generer_note(e, ET.cas_actif(e), INFOS)
    return [" ".join(p.get_text().split()) for p in pymupdf.open(stream=pdf, filetype="pdf")]


def tout(e) -> str:
    return " ⏐ ".join(list(ecran(e).values()) + [dessins_note(e)] + note(e))


# ================================================================
print("\n=== 1. K4.4/K5.3b · la saisie relue telle que saisie (écran, dessins, note) ===")
e = etat(("fixation/platine/tp", "10,5"))
ec, nt, dn = ecran(e), note(e), dessins_note(e)
# (la suite suit, audit du 23/12/2026, CORN-01) la torsion des ailes gouverne la platine par défaut : « · torsion » au récapitulatif
chk("t_p = 10,5 : « Platine 150 × 150 × 10.5 » (écran, dessin, note) et « t p = 11 mm » → « 10,5 », partout",
    "Platine 150 × 150 × 10,5" in ec["resultat"] and re.search(r"\bt ?p ?10,5\b", ec["vues"]) and "Platine 150 × 150 × 10,5 · 4 chevilles M12" in dn
    and "t p = 10,5 mm" in ec["volets"] and "Platine 150 × 150 × 10,5 · torsion" in nt[0] and "tp = 10,5 mm" in nt[0]
    and "Platine 150 × 150 × 10,5 · 4 chevilles M12" in nt[1] and "10.5" not in " ".join(list(ec.values()) + nt + [dn])
    and not re.search(r"\bt ?p ?1[01]\b(?!,)", ec["vues"])
    and "t p = 11 mm" not in ec["volets"] and "tp = 11 mm" not in nt[0], (ec["resultat"][:300], nt[0][:200]))
e = etat(("geometrie/pente", "30,5"))
t = tout(e)
chk("pente 30,5° : « rampant, pente 30.5° » (en-têtes, données, note) et « pente 31° » (élévation) → « 30,5° »",
    "rampant, pente 30,5°" in t and "30.5" not in t and "pente 31°" not in t)
e = etat(("remplissage/entraxe", "110,125"))
# (lot DH, étape 5, E2 — le harnais SUIT : l'indice d'un symbole de dessin est composé, « e_b » se lit « e b », « q_h » « q h »)
ec, nt, dn = ecran(e), note(e), dessins_note(e)
chk("e_b = 110,125 : la cote « e_b 110,1 » (élévation) et « e = 110.125 mm » (bandeau, conclusion) → « 110,125 » ; la pastille de l'écran aussi (« e 110,125 », pas « e 110 »)",
    "e b 110,125" in dn and re.search(r"\be 110,125\b", ec["vues"]) and not re.search(r"\be 110\b(?!,)", ec["vues"])
    and not re.search(r"110,1(?!25)", " ".join(list(ec.values()) + nt + [dn])) and "110.125" not in " ".join(nt)
    and "e = 110,125 mm" in nt[0])
e = etat(("fixation/soudure/a", "4,125"))
ec, nt = ecran(e), note(e)
chk("a = 4,125 : « a 4,1 » (coupe sur la fixation, écran et note p. 2, à côté de « a 4,125 » de la vue des soudures) et "
    "« cordon d'angle a = 4.125 mm » → « 4,125 »",
    "a 4,125" in ec["vues"] and "cordon d'angle a = 4,125 mm" in nt[0] and not re.search(r"\ba 4,1(?!25)", " ".join(list(ec.values()) + nt))
    and "4.125" not in " ".join(nt) and "gorge a = 4,125 mm" in ec["resultat"])
e = etat(("fixation/ancrage/NRd", "9,125"), ("fixation/ancrage/VRd", "12,125"))
nt = note(e)
chk("N_Rd = 9,125, V_Rd = 12,125 (ELS) : « M12 (NRd 9.125 kN, VRd 12.125 kN) » → « 9,125 », « 12,125 »",
    "NRd 9,125 kN, VRd 12,125 kN" in nt[0] and "9.125" not in " ".join(nt))
e = etat(("methode/mode", "eurocode"), ("fixation/ancrage/NRd", "9,125"), ("fixation/ancrage/VRd", "12,125"))
ec, nt = ecran(e), note(e)
chk("Eurocode, une LIMITE saisie (D4 a) : « Traction 4,95 ≤ 9,1 kN », « F t,Rd = 9,1 kN » et « 0,1688/12,13 » → « 9,125 », "
    "« 12,125 » (la limite écrite plus favorable que la saisie)",
    "Traction 4,95 ≤ 9,125 kN" in ec["resultat"] and "F t,Rd = 9,125 kN" in ec["volets"] and "0,1688/12,125" in ec["volets"]
    and "4,95/9,125" in " ".join(nt) and "0,1688/12,125" in " ".join(nt) and "12,13" not in " ".join(list(ec.values()) + nt)
    and "≤ 9,1 kN" not in ec["resultat"], ec["resultat"][:400])
e = etat(("methode/fleche_mode", "mm"), ("methode/fleche_val", "10,25"))
ec, nt = ecran(e), note(e)
chk("flèche admissible saisie 10,25 mm (D4 a) : « Flèche 7,01 ≤ 10,3 mm », « fadm = 10,3 mm », « ηf = 7,01/10,3 » (68,1 % "
    "par la formule écrite, 68,4 % imprimé) → « 10,25 » partout",
    "Flèche 7,01 ≤ 10,25 mm" in ec["resultat"] and "f adm = 10,25 mm" in ec["volets"] and "fadm = 10,25 mm" in nt[0]
    and "ηf = f/fadm = 7,01/10,25" in nt[0] and "10,3" not in " ".join(list(ec.values()) + nt), ec["resultat"][:300])
# (27/12/2026, réunion de l'étape 5) au millième, elle garde ses trois décimales — la règle des quatre chiffres d'un résultat CALCULÉ
# (« Z = 10,3 kN ») l'écrivait « 10,13 », la garde des saisies relues l'a vu ; au-delà du millième, elle n'est plus une saisie et
# suit la règle des formules — l'écran TOMBAIT (« IndexError : tuple index out of range »)
e = etat(("methode/fleche_mode", "mm"), ("methode/fleche_val", "10,125"))
ec, nt = ecran(e), note(e)
chk("flèche admissible saisie 10,125 mm : « fadm = 10,125 mm » à l'écran et dans la note (jamais « 10,13 »)",
    "f adm = 10,125 mm" in ec["volets"] and "fadm = 10,125 mm" in nt[0] and "10,13" not in " ".join(list(ec.values()) + nt), ec["volets"][:300])
e = etat(("methode/fleche_mode", "mm"), ("methode/fleche_val", "10,1234"))
ec, nt = ecran(e), note(e)
chk("flèche admissible saisie 10,1234 mm : l'écran et la note s'écrivent (avant : IndexError), « fadm = 10,12 mm »",
    "f adm = 10,12 mm" in ec["volets"] and "fadm = 10,12 mm" in nt[0], re.findall(r".{30}adm = 10.{12}", ec["volets"])[:3])
# (lot DH, étape 5 : une ligne de calcul de l'ÉCRAN sépare ses milliers, « 1 100,5 », comme le résultat ; la note garde « 1100,5 »)
e = etat(("geometrie/H", "1100,5"))
t = tout(e)
# (lot DH, étape 5, S3 point 10 — le harnais SUIT : les formules écrivent leurs milliers à l'espace fine, « 1100,5 » → « 1 100,5 »)
chk("H = 1100,5 : « P₁·H = 0,45 × 1101 » (quatre chiffres significatifs) → « × 1 100,5 »",
    "× 1 100,5" in t and "1101" not in t and "1 101" not in t, re.findall(r".{20}1 ?10[01].{10}", t)[:3])
e = etat(("methode/E", "210000,125"))
ec, nt = ecran(e), note(e)
chk("E = 210000,125 (reliquat 48) : « E = 210 000 » (note) et « 3 × 210000 × … » (substitutions) → « 210 000,125 », "
    "« 210 000,125 » (étape 5 : les milliers des formules)", "E = 210 000,125 N/mm²" in nt[0] and "3 × 210 000,125 ×" in nt[0]
    and "3 × 210 000,125 ×" in ec["volets"] and not re.search(r"210 ?000(?![,\d])", " ".join(nt)), nt[0][:300])
e = etat(("methode/fleche_val", "100,125"))
t = tout(e)
chk("x = 100,125 : « 1100/100,1 » (substitution) → « 1 100/100,125 »", "1 100/100,125" in t and not re.search(r"(?<!1 )100,1(?!25)", t),
    re.findall(r".{12}100,1(?!25).{8}", t)[:3])
# (étape 5, S3 point 7 bis) une largeur d'influence CALCULÉE — 7 200 mm en sept travées, 7200/7 — n'a pas les décimales d'une saisie
e = etat(("geometrie/troncons/0/L", "7200"), ("geometrie/troncons/0/s_max", "1100"))
ec, nt = ecran(e), note(e)
chk("s_trib = 7200/7 : « P₁ = 0,5 × 1028,571/10³ » (les trois décimales d'une saisie) → « 0,5 × 1 029/10³ = 0,514 kN » (écran, note)",
    all(re.search(r"0,5 × 1 029/10 ?[³3] = 0,514 kN", x) and "028,571/" not in x for x in (ec["volets"], nt[0])),
    (re.findall(r".{20}1 ?02[89].{14}", ec["volets"])[:2], re.findall(r".{20}1 ?02[89].{14}", nt[0])[:2]))
e = etat(("type", "lisses"), ("geometrie/forme", "L"), ("charges/categorie", "C1"), ("charges/Qr", "0,625"), ("charges/qr", "0,625"),
         ("charges/qv", "0,625"))
ec, nt, dn = ecran(e), note(e), dessins_note(e)
t = " ".join(list(ec.values()) + nt + [dn])
chk("Q_r = q_r = q_v = 0,625 : « Q_r = 0,63 kN » (dessins), « 0,62 kN » (tableau des charges), « 0,63 » (substitutions) → "
    "« 0,625 »", "Q r = 0,625 kN" in dn and "q v = 0,625 kN/m" in dn and "0,625 kN/m²" in nt[0]
    and re.search(r"Q ?r ?0,625 kN", ec["vues"]) and re.search(r"q ?v ?0,625 kN/m", ec["vues"]) and re.search(r"q ?r ?0,625 kN/m²", ec["vues"])
    and not re.search(r"0,6[23](?!\d)", t), re.findall(r".{30}0,6[23](?!\d).{10}", t)[:3])
e = etat(("charges/categorie", "perso"), ("charges/qh", "0,905"))
t = tout(e)
chk("q_h = 0,905 : « q_h = 0,91 kN/m » (dessins, substitutions) → « 0,905 »", "q h = 0,905 kN/m" in t and "0,91" not in t)

# ================================================================
print("\n=== 2. Reliquat 18 · les longueurs saisies en mm, écrites en m par la règle des mètres ===")
e = etat(("geometrie/troncons/0/entraxes", "905 905 905 905"))
ec, nt, dn = ecran(e), note(e), dessins_note(e)
# (25/12/2026 — la suite SUIT : la tête du résultat dit la longueur et le nombre de travées, « 3,62 m · 4 travées », la phrase entière du moteur
#  au survol ; l'entraxe se lit sur l'élévation, « 4 × 905 »)
chk("entraxes de 905 mm : « 3,62 m en 4 travées de 0,91 m » à côté de « portée 905 mm » → « de 0,905 m » (écran, note)",
    "3,62 m · 4 travées" in ec["resultat"] and 'title="droit : 3,62 m en 4 travées de 0,905 m' in G.resultat(e)["resultat"] and "4 × 905" in ec["vues"]
    and "3,62 m en 4 travées de 0,905 m" in nt[0] and "0,91" not in " ".join(list(ec.values()) + nt + [dn])
    and "portée 905 mm" in nt[0], nt[0][:300])

# ================================================================
print("\n=== 3. Reliquat 30 · une grandeur, une écriture (les efforts calculés) ===")
e = etat(("methode/mode", "eurocode"))
ec, nt, dn = ecran(e), note(e), dessins_note(e)
chk("Eurocode : « V = 0,68 kN » (ligne d'efforts, coupe sur la fixation) à côté de « V_y = 0,675 kN » (vue de la soudure) → "
    # (étape 5, S3 point 7 — le harnais SUIT : une petite valeur calculée garde trois chiffres utiles ; l'étape 4 écrivait
    #  « M = 0,74 » partout, à deux décimales)
    "« V = 0,675 kN » partout ; « M = 0,743 kN·m » (0,675 × 1,1) partout, à trois chiffres utiles",
    "V = 0,675 kN" in dn and "V = 0,675 kN" in " ".join(nt) and "0,68 kN" not in " ".join(list(ec.values()) + nt + [dn])
    and "M = 0,743 kN·m" in dn and "0,74 kN·m" not in " ".join(list(ec.values()) + nt + [dn]), re.findall(r"V = [\d,]+ kN", " ".join(nt))[:6])
e = etat()
nt = note(e)
chk("le tableau des montants : « 0,23 » (P du montant d'extrémité, .2f au pair) → « 0,225 », la charge écrite comme dans la formule",
    " 0,225 " in f" {nt[1]} " and " 0,23 " not in f" {nt[1]} ", nt[1][:200])

# ================================================================
print("\n=== 4. Les messages : la pince départagée, jamais « −0 », la saisie telle que tapée ===")
e = G.nouvel_etat()
msg = G.modifier(e, ["fixation", "platine", "bp"], "133,58")
r = ET.verifier(G.normaliser(e)["cas"][0])
pince = next((m for m in r["messages"] if "pince" in m), "")
chk("b_p = 133,58 : « pince e₁ = … = 16,8 mm < 1,2·d₀ = 16,8 mm » (a < a) → « 16,79 mm < 1,2·d₀ = 16,8 mm »",
    msg is None and "= 16,79 mm < 1,2·d₀ = 16,8 mm" in pince, pince)
cas = G.normaliser(G.nouvel_etat())["cas"][0]
m1 = ET.controle_saisie(cas, ["fixation", "platine", "tp"], -0.001)
m2 = ET.controle_saisie(cas, ["methode", "fleche_val"], 0.999)
chk("t_p = −0,001 : « t_p = −0 mm » → « t_p = −0,001 mm » ; x = 0,999 : « L/1 — x doit dépasser 1 » → « L/0,999 »",
    "t_p = −0,001 mm" in m1 and "−0 mm" not in m1 and "L/0,999" in m2 and "L/1 " not in m2, (m1, m2))

print("\n=== 5. D11 · le champ « Entraxes imposés » à la française, lu dans les deux écritures ===")
LUS = {"905 ; 905,5": [905.0, 905.5], "905;905,5": [905.0, 905.5], "1200 900": [1200.0, 900.0], "1200, 900": [1200.0, 900.0],
       "1200,5 900": [1200.5, 900.0], "1200,5": [1200.5], "1200.5 900": [1200.5, 900.0], "": []}
faux = {t: G.lire_entraxes(t) for t in LUS if G.lire_entraxes(t) != LUS[t]}
chk("le champ se lit dans la nouvelle écriture (« ; » entre deux entraxes, « , » décimale) ET dans l'ancienne (espaces, « 1200, 900 », "
    "point décimal) ; « 1200,5 » est 1 200,5 mm, jamais 1 200 et 5", not faux, faux)
refus = []
for t in ("1200,900", "900,900,900", "1,2 ; 1,5", "abc"):
    try:
        G.lire_entraxes(t)
    except ValueError as e:
        refus.append(str(e))
chk("l'écriture AMBIGUË (sans « ; », une virgule suivie de trois chiffres : « 1200,900 », 1 200,9 mm ou 1 200 et 900 comme l'ancien "
    "écran la lisait) est refusée avec la règle, jamais lue en silence ; des mètres (« 1,2 ; 1,5 ») et un mot aussi",
    len(refus) == 4 and "ambigus" in refus[0] and "« ; »" in refus[0], refus)
chk("le champ s'écrit « 1200,5 ; 900 » (avant « 1200.5 900 ») et se relit à l'identique", G.texte_entraxes([1200.5, 900.0]) == "1200,5 ; 900"
    and G.lire_entraxes(G.texte_entraxes([1200.5, 900.0, 905.125])) == [1200.5, 900.0, 905.125], G.texte_entraxes([1200.5, 900.0]))
# un état ENREGISTRÉ avant (ses entraxes en nombres, saisis « 1200.5 900 » à l'ancien écran) : il s'ouvre et calcule à l'identique,
# et son champ, relu tel qu'écrit maintenant, redonne les mêmes nombres
anc = G.normaliser(G.nouvel_etat())
anc["cas"][0]["geometrie"]["troncons"][0]["entraxes"] = [1200.5, 900.0, 905.0, 594.5]
import json as _json  # noqa: E402
r0 = ET.verifier(ET.normaliser_cas(_json.loads(_json.dumps(anc))["cas"][0]))
nouv = G.normaliser(_json.loads(_json.dumps(anc)))
champ = G.texte_entraxes(nouv["cas"][0]["geometrie"]["troncons"][0]["entraxes"])
msg = G.modifier(nouv, ["geometrie", "troncons", "0", "entraxes"], champ)
r1 = ET.verifier(ET.normaliser_cas(nouv["cas"][0]))
chk(f"un état enregistré (entraxes 1200,5 · 900 · 905 · 594,5) s'ouvre et calcule à l'identique ; son champ « {champ} », relu, redonne "
    "les mêmes nombres", msg is None and nouv["cas"][0]["geometrie"]["troncons"][0]["entraxes"] == [1200.5, 900.0, 905.0, 594.5]
    and r0.get("taux_max") == r1.get("taux_max") and [(e["cle"], e.get("libelle"), e["taux"]) for e in r0["elements"]]
    == [(e["cle"], e.get("libelle"), e["taux"]) for e in r1["elements"]] and r0["geometrie"]["entraxes"] == r1["geometrie"]["entraxes"],
    (msg, r0.get("taux_max"), r1.get("taux_max")))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
