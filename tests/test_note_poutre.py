# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Poutres béton armé » sur le site (api_web/note_poutre.py), vérifiée en Python ordinaire.

- UN SEUL CALCUL : pour chaque cas, la planche donnée au kit (``NP.planche``) porte les grandeurs du moteur du site,
  elles-mêmes — h_min, A_s,req, A_s,min, A_s,max, A_s posé, τ, τ_adm, s_th, s_max, s_lim, A_st, états : la note dit ce que
  l'écran affiche parce qu'elle lit les mêmes nombres (jusqu'au 29/12/2026, un second calcul, celui de l'ancien écran,
  remplissait la planche, et cette suite comparait les deux) ;
- les cadres partiels et les épingles gardent leurs barres ; ce que la note écrit depuis toujours est tenu (une ligne
  d'effort tranchant après l'autre, la limite de la bande IV au-delà d'elle, une ligne seule sans effort tranchant) ;
- le site complète chaque planche : abscisses et étiquettes « L1 : 2Ø16 » des lits, latérales, dispositions
  constructives, état (jamais « Vérifié » sans effort) ;
- la note sort en PDF (garde + une planche par section, toutes poutres) ; le routeur la rend en base 64 ; un fichier
  binaire mal formé est refusé ;
- la note se fait SANS fontTools ni Pillow (comme dans le navigateur), avec les seules polices du paquet.

    python3 tests/test_note_poutre.py
"""
import base64
import copy
import json
import os
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import note_poutre as NP  # noqa: E402
from api_web import poutre as P  # noqa: E402
from api_web import routeur as R  # noqa: E402
from beton.poutre import entree as EN  # noqa: E402
from beton.poutre import moteur as MO  # noqa: E402
from ndc_pdf import data as ND  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:260]}"))


def proche(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def cas(*saisies, base=None):
    e = copy.deepcopy(base) if base else P.nouvel_etat()
    for chemin, valeur in saisies:
        msg = P.modifier(e, chemin, valeur)
        assert msg is None, (chemin, valeur, msg)
    return e


S0 = ["sections", 0]
CAS = {
    "poutre neuve (sans effort)": cas(),
    "travée 30 × 60, 3Ø20, M = 120, V = 40": cas((["b"], 30), (["h"], 60), (S0 + ["M_inf"], 120), (S0 + ["V"], 40),
                                               (S0 + ["inf", 0, "n"], 3), (S0 + ["inf", 0, "d"], 20), (S0 + ["pas"], 20)),
    "appui M_sup = 90, deux lits en haut": cas((S0 + ["M_sup"], 90), (S0 + ["V"], 60), (S0 + ["sup", "+"], 1), (S0 + ["pas"], 15)),
    "trois lits inférieurs de Ø différents": cas((["h"], 70), (S0 + ["M_inf"], 260), (S0 + ["inf", 0, "n"], 4), (S0 + ["inf", 0, "d"], 25),
                                                 (S0 + ["inf", "+"], 1), (S0 + ["inf", 1, "d"], 20), (S0 + ["inf", "+"], 1), (S0 + ["inf", 2, "d"], 16)),
    "positions imposées (lit 1 et entraxe du lit 2)": cas((S0 + ["M_inf"], 80), (S0 + ["inf", "+"], 1), (S0 + ["inf", 0, "pos"], "5,5"),
                                                         (S0 + ["inf", 1, "pos"], "4")),
    "centre de gravité imposé": cas((S0 + ["M_inf"], 70), (S0 + ["yG_inf"], "6,5")),
    "deux cadres (intérieur) et une épingle": cas((["b"], 35), (S0 + ["V"], 160), (S0 + ["M_inf"], 150), (S0 + ["inf", 0, "n"], 5),
                                                  (S0 + ["etriers", "+"], "etrier"), (S0 + ["etriers", "+"], "epingle"), (S0 + ["pas"], 12)),
    "trois cadres côte à côte": cas((["b"], 50), (["h"], 80), (S0 + ["V"], 300), (S0 + ["inf", 0, "n"], 6), (S0 + ["etriers", "+"], "etrier"),
                                    (S0 + ["etriers", "+"], "etrier"), (S0 + ["etriers", 1, "de"], 1), (S0 + ["etriers", 1, "a"], 3),
                                    (S0 + ["etriers", 2, "de"], 4), (S0 + ["etriers", 2, "a"], 6)),
    "barres inclinées (τ en bande IV)": cas((S0 + ["V"], 250), (S0 + ["etriers", 0, "d"], 12), (S0 + ["pas"], 8)),
    "surchargée (M = 400)": cas((S0 + ["M_inf"], 400), (S0 + ["V"], 400)),
    "B400, γs 1,15, C20/25": cas((["fyk"], "400"), (["gamma_s"], "1,15"), (["beton"], "C20/25"), (S0 + ["M_inf"], 60), (S0 + ["V"], 30)),
    "enrobage nul (lu 3 cm) et jeux": cas((["enrobage"], 0), (["jeu_premier_lit"], "0,5"), (["jeu_entre_lits"], 2), (S0 + ["M_inf"], 90),
                                          (S0 + ["inf", "+"], 1)),
    "deux sections, entraxe horizontal imposé": cas((S0 + ["M_inf"], 110), (S0 + ["inf", 0, "rep"], "entraxe"), (S0 + ["inf", 0, "sh"], 8),
                                                   (["sections", "+"], 1), (["sections", 1, "M_sup"], 75), (["sections", 1, "V"], 50)),
    "latérales imposées (h = 90)": cas((["h"], 90), (S0 + ["M_inf"], 200), (S0 + ["laterales", "n"], 3), (S0 + ["laterales", "d"], 12)),
}
CAS["deux poutres (γs différents)"] = cas((["gamma_s"], "1,15"), base=cas((S0 + ["M_inf"], 50), base=CAS["travée 30 × 60, 3Ø20, M = 120, V = 40"]))
P.gerer_elements(CAS["deux poutres (γs différents)"], "ajouter")
# (le harnais SUIT, audit du 23/12/2026, BETO-11 : la poutre ajoutée reprend le γs de la poutre ouverte, 1,15 ; elle repartait de 1,5)
P.modifier(CAS["deux poutres (γs différents)"], ["gamma_s"], "1,5")
P.modifier(CAS["deux poutres (γs différents)"], S0 + ["M_inf"], 95)

# 1. un seul calcul : la planche porte les grandeurs du moteur du site, elles-mêmes
# (29/12/2026, migration, étape 5 — la suite SUIT : elle comparait, à 1e-9 près, le second calcul de la planche
#  — modules/export_pdf._compute_section, sur les valeurs traduites par api_web/poutre_streamlit.valeurs — au moteur du
#  site. Le second calcul et la traduction sont retirés : la planche LIT le moteur. La liste des paires, écrite ici à la
#  main, reste : elle tient la table des noms de NP.planche, à l'égalité exacte.)
def ecarts_planche():
    """([écarts], sections, grandeurs lues) : chaque grandeur de la planche face à celle du moteur, sur tous les cas. La
    liste des paires est celle du test, pas la table de ``NP.planche``."""
    ecarts, compte = [], [0, 0]
    for nom, e in CAS.items():
        for bi, p in enumerate(e["poutres"]):
            p = EN.normaliser(p)
            calc = MO.verifier(p)
            for rs in calc["sections"]:
                compte[0] += 1
                Rp = NP.planche(rs)
                g, geo = rs["grandeurs"], rs["geometrie"]
                etats = {v["cle"]: v["etat"] for v in rs["verifications"]}
                paires = [("h_min", Rp["h_min_poutre"], g["h_min"]), ("hu_min", Rp["hmin"], g["hu_min"]),
                          ("M_hauteur", Rp["M_max"], g["M_hauteur"]), ("yG_hauteur", Rp["e_cdg_gov"], g["yG_hauteur"]),
                          ("d_inf", Rp["di"], g["d_inf"]), ("d_sup", Rp["ds"], g["d_sup"]), ("d_cis", Rp["dsh"], g["d_cisaillement"]),
                          ("As_req_inf", Rp["As_req_inf"], g["As_req_inf"]), ("As_req_sup", Rp["As_req_sup"], g["As_req_sup"]),
                          ("As_min_inf", Rp["As_min_inf"], g["As_min_inf"]), ("As_min_sup", Rp["As_min_sup"], g["As_min_sup"]),
                          ("As_max", Rp["As_max"], g["As_max"]), ("As_inf", Rp["geo_inf"]["As"], g["As_inf"]),
                          ("As_sup", Rp["geo_sup"]["As"], g["As_sup"]), ("yG_inf", Rp["geo_inf"]["e_cdg"], geo["inf"]["yG"]),
                          ("yG_sup", Rp["geo_sup"]["e_cdg"], geo["sup"]["yG"]), ("fyd", Rp["fyd"], g["fyd"]),
                          ("enrobage", Rp["enrob_beton"], g["enrobage_calcul"]), ("etat_h", Rp["etat_h"], etats["hauteur"]),
                          ("etat_inf", Rp["etat_inf"], etats["inf"]), ("etat_sup", Rp["etat_sup"], etats["sup"]),
                          ("M_sup compté", Rp["has_Msup"], g["M_sup"] > 0)]
                for face in ("inf", "sup"):
                    paires += [(f"lits {face}", [(x["n"], x["d"], x["e"], x["e_reel"], x["As"]) for x in Rp[f"geo_{face}"]["lits"]],
                                [(x["n"], x["d"], x["distance"], x["reel"], x["As"]) for x in geo[face]["lits"]])]
                Sh = Rp["shear"]
                if g["V"] > 0:
                    paires += [("tau", Sh["tau"], g["tau"]), ("tau_lim", Sh["tau_lim"], g["tau_lim"]), ("Ast", Sh["Ast"], g["Ast"]),
                               ("s_th", Sh["pas_th"], g["s_th"]), ("s_max", Sh["s_max"], g["s_max"]), ("s_lim", Sh["pas_lim"], g["s_lim"]),
                               ("pas", Sh["pas"], g["pas"]), ("V", Sh["V"], g["V"]), ("etat_tau", Sh["etat_tau"], etats["tau"])]
                elif Sh is not None:
                    ecarts.append((nom, rs["nom"], "shear sans V"))
                compte[1] += len(paires)
                for cle, a, b in paires:
                    if not (a == b and type(a) is type(b)):
                        ecarts.append((nom, bi, rs["nom"], cle, a, b))
    return ecarts, compte[0], compte[1]


ecarts, n_sections, n_paires = ecarts_planche()
chk(f"un seul calcul : {len(CAS)} cas, {n_sections} sections, {n_paires} grandeurs lues — la planche porte celles du moteur du "
    "site, à l'égalité exacte", not ecarts and n_sections >= 17 and n_paires >= 17 * 24, ecarts[:4])
chk("le second calcul n'existe plus : ni modules/export_pdf.py, ni la traduction api_web/poutre_streamlit.py, ni NP.valeurs",
    not any(os.path.exists(os.path.join(RACINE, *x)) for x in (("modules", "export_pdf.py"), ("api_web", "poutre_streamlit.py")))
    and not hasattr(NP, "valeurs"))
# … et le contrôle est prouvé par MUTATION : une grandeur mal nommée dans la table, une autre décalée — il rougit
VRAIS_NOMS, VRAIE_PLANCHE = dict(NP.NOMS_PLANCHE), NP.planche
NP.NOMS_PLANCHE["di"] = "d_sup"
try:
    mal_nommee = ecarts_planche()[0]
finally:
    NP.NOMS_PLANCHE.clear()
    NP.NOMS_PLANCHE.update(VRAIS_NOMS)
NP.planche = lambda rs: {**VRAIE_PLANCHE(rs), "hmin": VRAIE_PLANCHE(rs)["hmin"] + 0.5}
try:
    decalee = ecarts_planche()[0]
finally:
    NP.planche = VRAIE_PLANCHE
chk("mutation · une grandeur mal nommée dans la table (d inférieur lu sur d supérieur), puis h_u,min décalée de 0,5 cm : "
    "le contrôle du calcul unique rougit, et il repasse la table remise",
    any(x[3] == "d_inf" for x in mal_nommee if len(x) == 6) and any(x[3] == "hu_min" for x in decalee if len(x) == 6)
    and not ecarts_planche()[0], (mal_nommee[:1], decalee[:1]))

# 2. ce que la note écrit depuis toujours (repris à l'identique le 29/12/2026 : ces contrôles le tiennent)
# (la suite SUIT : « les traductions sont nécessaires » lisait les clés de l'ancien écran — surcharges, from/to — dans
#  les valeurs traduites ; les mêmes faits se lisent maintenant sur la planche)
pl = NP.resultats(CAS["positions imposées (lit 1 et entraxe du lit 2)"])[0]
libre = NP.resultats(cas((S0 + ["M_inf"], 80), (S0 + ["inf", "+"], 1)))[0]
chk("les positions imposées arrivent dans la planche (lit 1 à 5,5 cm, lit 2 à 4 cm du lit 1) : d n'est plus celui des "
    "positions automatiques",
    [x["e_reel"] for x in pl["R"]["geo_inf"]["lits"]] == [5.5, 9.5] and pl["R"]["di"] != libre["R"]["di"]
    and pl["R"]["di"] == pl["site"]["grandeurs"]["d_inf"], ([x["e_reel"] for x in pl["R"]["geo_inf"]["lits"]], pl["R"]["di"], libre["R"]["di"]))
pl = NP.resultats(CAS["deux cadres (intérieur) et une épingle"])[0]
lignes = pl["stirrups"]
chk("le cadre intérieur et l'épingle gardent leurs barres (de … à)",
    [(g["brins"], g["from"], g["to"]) for g in lignes] == [(2, None, None), (2, 2, 4), (1, 3, 3)], [(g["brins"], g["from"], g["to"]) for g in lignes])
chk("les lignes d'effort tranchant s'écrivent une à une (« Étrier Ø10 + Étrier Ø10 + Épingle Ø10 »)",
    pl["R"]["shear"]["summary"] == "Étrier Ø10 + Étrier Ø10 + Épingle Ø10", pl["R"]["shear"]["summary"])
pl = NP.resultats(CAS["surchargée (M = 400)"])[0]
chk("au-delà de la bande IV, la limite écrite reste τ_adm,IV", pl["site"]["grandeurs"]["bande_tau"] == "hors"
    and pl["R"]["shear"]["nom_lim"] == "tau_adm,IV" and pl["R"]["shear"]["tau_lim"] == pl["site"]["grandeurs"]["tau_lim"],
    (pl["site"]["grandeurs"]["bande_tau"], pl["R"]["shear"]["nom_lim"]))
seule = ((S0 + ["inf", 0, "n"], 4), (S0 + ["etriers", 0, "type"], "epingle"), (S0 + ["etriers", 0, "de"], 1))
sans_v, avec_v = NP.resultats(cas(*seule))[0], NP.resultats(cas(*seule, (S0 + ["V"], 40)))[0]
# (à trancher à l'étape 7 : sans effort tranchant, la planche d'origine ne gardait qu'une ligne, sans ses barres — une
#  épingle seule posée sur la barre 1 est dessinée à la barre du milieu ; avec un effort tranchant, sur la barre 1)
chk("une ligne SEULE sans effort tranchant est donnée sans ses barres (comme avant) ; avec un effort tranchant, avec elles",
    [(g["brins"], g["from"], g["to"]) for g in sans_v["stirrups"]] == [(1, None, None)]
    and [(g["brins"], g["from"], g["to"]) for g in avec_v["stirrups"]] == [(1, 1, 1)] and sans_v["R"]["shear"] is None,
    (sans_v["stirrups"], avec_v["stirrups"]))

# 3. ce que le site ajoute à chaque planche
pl = NP.resultats(CAS["trois lits inférieurs de Ø différents"])
lits = pl[0]["R"]["geo_inf"]["lits"]
chk("les lits portent « L1 : 4Ø25 », « L2 : 4Ø20 », « L3 : 4Ø16 » et leurs abscisses (cm)",
    [l_["label"] for l_ in lits] == ["L1 : 4Ø25", "L2 : 4Ø20", "L3 : 4Ø16"] and all(len(l_["x"]) == l_["n"] for l_ in lits), [l_.get("label") for l_ in lits])
sec = ND.construire_sections(pl)[0]
chk("… la coupe de la planche reprend étiquettes et abscisses (mm)",
    [lab for lab, _ in sec["coupe"]["labs_inf"]] == ["L1 : 4Ø25", "L2 : 4Ø20", "L3 : 4Ø16"]
    and sec["coupe"]["lits_inf"][0]["xs"] == [x * 10.0 for x in lits[0]["x"]], sec["coupe"]["labs_inf"])
chk("… et une cinquième vérification : les dispositions constructives", [v["titre"] for v in sec["verifs"]][-1] == "Dispositions constructives",
    [v["titre"] for v in sec["verifs"]])
pl = NP.resultats(CAS["poutre neuve (sans effort)"])
chk("une section sans effort n'est jamais « Vérifié » : « Données incomplètes »", pl[0]["etat_label"] == NP.ETAT_INCOMPLET
    and ND.construire_sections(pl)[0]["etat"] == NP.ETAT_INCOMPLET, pl[0].get("etat_label"))
pl = NP.resultats(cas((["jeu_entre_lits"], 1), (S0 + ["M_inf"], 40), (S0 + ["V"], 20), (S0 + ["pas"], 20), (S0 + ["inf", "+"], 1)))
# (la règle de position du 13/11/2026 : les lits posés l'un sur l'autre à leurs positions RÉELLES, séparés du seul jeu entre
#  lits — 1 cm saisi ici, le défaut d'avant le 13/11/2026 (2,5 cm depuis) : 10 mm libres ; l'ancienne règle, arrondie, en
#  laissait 14)
chk("deux lits Ø16 au jeu d'avant (1 cm, saisi) : la planche est « Non vérifié » (10 mm libres — le jeu entre lits — < 25 mm : "
    "non conforme, EC2 8.2(2))",
    pl[0]["etat_label"] == "Non vérifié"
    and any(v["etat"] == "ko" and "10 mm" in v["texte"] for v in ND.construire_sections(pl)[0]["verifs"][-1]["verdicts"]),
    (pl[0]["etat_label"], [v["texte"] for v in ND.construire_sections(pl)[0]["verifs"][-1]["verdicts"] if v["etat"] == "ko"]))
pl = NP.resultats(CAS["latérales imposées (h = 90)"])
chk("les latérales imposées (3 Ø12 par face) remplacent la règle automatique", pl[0]["peau"]["n"] == 3 and pl[0]["peau"]["d"] == 12
    and "2×3 Ø12" in ND.construire_sections(pl)[0]["coupe"]["peau"]["label"], pl[0]["peau"])
pl = NP.resultats(CAS["deux poutres (γs différents)"])
chk("deux poutres : une planche par section de chaque poutre, chacune avec SON γs",
    [x["poutre"] for x in pl] == ["V1", "V2"] and proche(pl[0]["R"]["gamma_s"], 1.15) and proche(pl[1]["R"]["gamma_s"], 1.5), [x["poutre"] for x in pl])

# 4. (29/12/2026, migration, étape 5 — la suite SUIT : « sans les clés du site, la note de Streamlit est inchangée »
#  rendait une planche par l'ancien générateur, retiré ; le rendu d'origine du kit reste tenu par son jeu d'essai figé,
#  tests/test_export_pdf_ndc.py § 1)

# 5. le PDF : garde + une planche par section ; le routeur le rend en base 64
e = CAS["deux sections, entraxe horizontal imposé"]
octets = NP.pdf(e, {"nom_projet": "Essai"})
chk("la note est un PDF : la garde et une planche par section (3 pages)", octets[:5] == b"%PDF-" and octets.count(b"/Type /Page\n") + octets.count(b"/Type /Page ") >= 3,
    octets[:8])
r = json.loads(R.traiter(json.dumps({"module": "poutre", "action": "telecharger", "etat": e, "quoi": "note_pdf",
                                     "infos": {"nom": "Note <b>", "chantier": "Chantier", "indice": "B"}})))
f = r.get("fichier") or {}
chk("le routeur rend la note en base 64, nommée d'après la note (nom de fichier sûr)",
    r["ok"] and f.get("type") == "application/pdf" and base64.b64decode(f["base64"])[:5] == b"%PDF-" and f["nom"] == "Note de calcul - Note -b.pdf",
    (r.get("erreur"), f.get("nom")))
r = json.loads(R.traiter(json.dumps({"module": "poutre", "action": "telecharger", "etat": e, "quoi": "autre"})))
chk("un autre fichier que la note est refusé avec un message", not r["ok"] and "inconnu" in r["erreur"], r)
chk("refus_fichier : un PDF au base 64 illisible est refusé", C.refus_fichier({"nom": "a.pdf", "type": "application/pdf", "base64": "@@@"}) is not None)
chk("refus_fichier : un PDF sans contenu est refusé", C.refus_fichier({"nom": "a.pdf", "type": "application/pdf"}) is not None)
chk("refus_fichier : un PDF valide passe", C.refus_fichier({"nom": "a.pdf", "type": "application/pdf", "base64": base64.b64encode(b"%PDF-1.4").decode()}) is None)
r = json.loads(R.traiter(json.dumps({"module": "taux", "action": "telecharger", "etat": None, "quoi": "x", "infos": {"nom": "y"}})))
chk("un module qui n'attend pas « infos » ne les reçoit pas (pas d'erreur de signature)", "infos" not in str(r.get("erreur", "")), r)

# 6. comme dans le navigateur : sans fontTools ni Pillow, avec les seules polices du paquet
SONDE = r"""
import sys, json, base64, os
sys.path.insert(0, {stub!r}); sys.path.insert(1, {racine!r})
class Refus:
    def find_spec(self, nom, chemin=None, cible=None):
        if nom.split(".")[0] in ("fontTools", "_rl_accel"):
            raise ImportError("refusé : " + nom)
sys.meta_path.insert(0, Refus())
from api_web import poutre as P, note_poutre as NP
e = P.nouvel_etat(); P.modifier(e, ["sections", 0, "M_inf"], 80)
o = NP.pdf(e, {{}})
import PIL
print(json.dumps({{"pdf": o[:5].decode(), "pil": PIL.__file__, "fonttools": "fontTools" in sys.modules}}))
"""
polices = os.path.join(RACINE, "ndc_pdf", "fonts")
sys.path.insert(0, os.path.join(RACINE, "site", "web"))
import constantes_site as K  # noqa: E402  (les listes du générateur, site/web/constantes_site.py : sans charger construire.py, qui lit tous les modules)
import shutil  # noqa: E402
import tempfile  # noqa: E402
tmp = tempfile.mkdtemp()
for f in K.NOTE_POLICES:
    shutil.copy(os.path.join(polices, f), tmp)
p_ = subprocess.run([sys.executable, "-c", SONDE.format(stub=os.path.join(RACINE, "site", "note_pdf"), racine=RACINE)],
                    capture_output=True, text=True, env={**os.environ, "NDC_FONT_DIR": tmp})
shutil.rmtree(tmp, ignore_errors=True)
try:
    out = json.loads(p_.stdout.strip().splitlines()[-1])
except Exception:  # noqa: BLE001
    out = {"erreur": p_.stderr[-500:]}
chk("sans fontTools, avec le Pillow factice et les seules polices du paquet : la note se fait",
    out.get("pdf") == "%PDF-" and out.get("pil", "").startswith(os.path.join(RACINE, "site", "note_pdf")) and out.get("fonttools") is False, out)

# 7. un enregistrement de l'ancienne application (poutre_ba.json) ne s'ouvre plus sur le site
# (28/12/2026, migration, étape 4 — la suite SUIT : elle tenait l'aller-retour valeurs() → depuis_streamlit() et la traduction
#  par le routeur. Le lecteur est retiré, décision du propriétaire. 29/12/2026, étape 5 : valeurs() l'est aussi, avec le
#  second calcul qu'elle alimentait — § 1.)
from api_web import poutre as PO  # noqa: E402
ANCIEN = {"streamlit": {"beams": [{"id": 1, "nom": "P1", "sections": [{"id": 1, "nom": "A"}]}],
                        "values": {"b1_b": 25, "b1_h": 50, "b1_sec1_M_inf": 90}}}
refus = [json.loads(R.traiter(json.dumps({"module": "poutre", "action": a, "etat": ANCIEN, **plus})))
         for a, plus in (("calculer", {}), ("modifier", {"chemin": ["poutres", 0, "b"], "valeur": "30"}),
                         ("telecharger", {"quoi": "note_pdf", "infos": {}}))]
chk("une note née de l'import d'un ancien fichier et jamais ouverte depuis (son état porte encore le fichier) n'est plus "
    "traduite : elle est REFUSÉE à chaque action, avec son message — jamais remplacée sans un mot par une note neuve",
    all(not r.get("ok") and (r.get("erreur") or "").endswith(PO.ANCIEN_FICHIER) for r in refus) and refus[0]["erreur"] == PO.ANCIEN_FICHIER
    and "poutre_ba.json" in PO.ANCIEN_FICHIER
    and "Traceback" not in json.dumps(refus[0].get("erreur")), [r.get("erreur") or r.get("ok") for r in refus])
neuve = json.loads(R.traiter(json.dumps({"module": "poutre", "action": "nouveau"})))
vides = [json.loads(R.traiter(json.dumps({"module": "poutre", "action": "calculer", "etat": e}))) for e in ({}, {"poutres": []})]
chk("un état sans poutre et sans ancien fichier reste une note neuve (la règle générale)",
    all(r.get("ok") and r["etat"] == neuve["etat"] for r in vides), [r.get("erreur") for r in vides])

# ---------------------------------------------------------------- la COUPE DESSINÉE de la planche = la géométrie du moteur
# On espionne le canevas pendant le dessin de chaque coupe (cercles, rectangles arrondis) et on relit les positions en mm
# depuis la face gauche et le bas du béton. Le cas du bureau (11/2026) : quatre barres en lit 1, deux étriers 1 → 3 et
# 2 → 4 — la planche décalait chaque barre d'un enrobage vers la droite et posait le second étrier hors de la poutre.
import ndc_pdf.kit as KIT  # noqa: E402
import ndc_pdf.section as SEC  # noqa: E402
import ndc_pdf.styles as STY  # noqa: E402
import tempfile  # noqa: E402


def coupes_dessinees(etat, retouche=None):
    """Chaque coupe dessinée par la note : {"b", "h", "c", "barres": [(x, y, r)], "cadres": [(x, y, w, h)]} en mm, et
    {"bord": le bord droit du cadre de la coupe, "textes": [(texte, gauche, droite)]} en points — chaque texte écrit par
    la coupe, mesuré dans sa police et son corps réels. ``retouche(sec)`` : un changement des données de la coupe avant
    le dessin (une étiquette plus longue que nature)."""
    vues, vrai, vrai_texte = [], SEC.draw_section, SEC.draw_text

    def espion(c, x, y, w, h, sec, st, **kw):
        tr = {"cercles": [], "rr": [], "rects": []}
        textes = []
        if retouche is not None:
            sec = copy.deepcopy(sec)
            retouche(sec)

        def texte(c_, x_, y_, txt, font, size, color=None, align="left", **k):
            lw = vrai_texte(c_, x_, y_, txt, font, size, color, align, **k)
            g = x_ - (lw if align == "right" else (lw / 2 if align == "center" else 0))
            textes.append((txt, g, g + lw))
            return lw

        class Canevas:
            def __getattr__(self, n):
                return getattr(c, n)

            def circle(self, cx, cy, r, *a, **k):
                tr["cercles"].append((cx, cy, r))
                return c.circle(cx, cy, r, *a, **k)

            def roundRect(self, x_, y_, w_, h_, r_, *a, **k):
                tr["rr"].append((x_, y_, w_, h_))
                return c.roundRect(x_, y_, w_, h_, r_, *a, **k)

            def rect(self, x_, y_, w_, h_, *a, **k):
                tr["rects"].append((x_, y_, w_, h_, k.get("stroke"), k.get("fill")))
                return c.rect(x_, y_, w_, h_, *a, **k)
        SEC.draw_text = texte
        try:
            out = vrai(Canevas(), x, y, w, h, sec, st, **kw)
        finally:
            SEC.draw_text = vrai_texte
        b, hh = sec["b"], sec["h"]
        ox, oy, bw, _ = next(r for r in tr["rects"] if r[4] == 1 and r[5] == 0 and abs(r[2] / r[3] - b / hh) < 1e-3)[:4]
        s_ = bw / b
        vues.append({"b": b, "h": hh, "c": sec["enrobage"],
                     "barres": [((cx - ox) / s_, (cy - oy) / s_, r / s_) for cx, cy, r in tr["cercles"]
                                if r / s_ >= 2.9 and -1 <= (cx - ox) / s_ <= b + 1],
                     "cadres": [((x_ - ox) / s_, (y_ - oy) / s_, w_ / s_, h_ / s_) for x_, y_, w_, h_ in tr["rr"]],
                     "bord": x + w, "textes": textes})
        return out
    STY.draw_section = KIT.draw_section = espion
    try:
        fd, chemin = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        d = NP.document(etat, {}, chemin)
        os.remove(chemin)
    finally:
        STY.draw_section, KIT.draw_section = vrai, vrai
    return vues, d.warnings


def poutre_bureau(etriers, inf=None, sup=None, b=25.0, h=50.0, **sec):
    p = EN.nouvelle_poutre()
    p.update({"nom": "P AXE H SS3", "b": b, "h": h})
    p["sections"][0].update({"M_inf": 90.0, "M_sup": 50.0, "V": 30.0, "pas": 20.0, "etriers": etriers,
                             "inf": inf or [{"n": 4, "d": 20}], "sup": sup or [{"n": 3, "d": 16}]})
    p["sections"][0].update(sec)
    return p


CAS_COUPE = {
    "bureau : 4Ø20, étriers 1→3 et 2→4": poutre_bureau([{"type": "etrier", "d": 10, "de": 1, "a": 3}, {"type": "etrier", "d": 10, "de": 2, "a": 4}]),
    "trois cadres sur 6Ø20 (complet, 2→3, 4→5)": poutre_bureau(
        [{"type": "etrier", "d": 8}, {"type": "etrier", "d": 8, "de": 2, "a": 3}, {"type": "etrier", "d": 8, "de": 4, "a": 5}],
        inf=[{"n": 6, "d": 20}], sup=[{"n": 6, "d": 16}], b=40.0),
    "deux lits superposés, étrier + épingle": poutre_bureau([{"type": "etrier", "d": 10}, {"type": "epingle", "d": 8}],
                                                           inf=[{"n": 4, "d": 20}, {"n": 2, "d": 20, "rep": "aligne"}], b=30.0),
    "trois lits, latérales, cadre intérieur 2→3": poutre_bureau([{"type": "etrier", "d": 10}, {"type": "etrier", "d": 10, "de": 2, "a": 3}],
                                                                inf=[{"n": 4, "d": 25}, {"n": 4, "d": 20, "pos": 5.0}, {"n": 2, "d": 16, "rep": "aligne", "pos": 4.5}],
                                                                sup=[{"n": 4, "d": 16}], b=35.0, h=90.0),
}
for nom, p in CAS_COUPE.items():
    vues, deb = coupes_dessinees({"poutres": [p]})
    v = vues[0]
    geo = MO.verifier(p)["sections"][0]["geometrie"]
    manquent = []
    for face in ("inf", "sup"):
        for j, lit in enumerate(geo[face]["lits"]):
            y = lit["reel"] * 10.0 if face == "inf" else v["h"] - lit["reel"] * 10.0      # la position RÉELLE (le dessin)
            for x in lit["x"]:
                if not any(abs(bx - x * 10.0) < 0.2 and abs(by - y) < 0.2 for bx, by, _ in v["barres"]):
                    manquent.append(f"{face} L{j + 1} x={x * 10.0:.1f}")
    chk(f"note · {nom} : chaque barre est dessinée où le moteur la pose — sa position RÉELLE, pas l'axe de calcul (mm, face gauche "
        "du béton)", not manquent,
        (manquent, sorted(round(b_[0], 1) for b_ in v["barres"])))
    fermes = [cd for cd in geo["etriers"]["cadres"] if cd["type"] != "epingle"]
    ecarts = []
    for cd in fermes:
        x0, x1, de = cd["x0"] * 10.0, cd["x1"] * 10.0, float(cd["d"])
        if not any(abs(x - (x0 + de / 2)) < 0.2 and abs(x + w - (x1 - de / 2)) < 0.2 and abs(y - (v["c"] + de / 2)) < 0.2 for x, y, w, _ in v["cadres"]):
            ecarts.append((round(x0, 1), round(x1, 1)))
    dedans = all(-0.01 <= x - 0.0 and x + w <= v["b"] + 0.01 for x, _, w, _ in v["cadres"])
    chk(f"note · {nom} : chaque cadre à son emprise exacte (nus extérieurs du moteur), tous DANS le béton",
        not ecarts and dedans and len(v["cadres"]) == len(fermes), (ecarts, [(round(x, 1), round(x + w, 1)) for x, _, w, _ in v["cadres"]]))
    chk(f"note · {nom} : la planche ne déborde pas (rien ne sort de la page)", not deb, deb)
    sec_n = ND.construire_sections(NP.resultats({"poutres": [p]}))[0]
    vd = sec_n["verifs"][-1]
    designes = sorted(it[1] for it in vd["items"] if it[0] == "k")
    chk(f"note · {nom} : chaque observation des dispositions a son verdict sur la planche ({len(vd['verdicts'])})",
        designes == list(range(len(vd["verdicts"]))), (designes, len(vd["verdicts"])))
b_ = CAS_COUPE["bureau : 4Ø20, étriers 1→3 et 2→4"]
vd = ND.construire_sections(NP.resultats({"poutres": [b_]}))[0]["verifs"][-1]
chk("note · le cas du bureau : les DEUX cadres sans barre haute dans un angle sont écrits (C1 et C2)",
    sum(1 for k in vd["verdicts"] if k["texte"].startswith("Cadre C")) == 2, [k["texte"] for k in vd["verdicts"]])
bj = copy.deepcopy(b_)
r0 = MO.verifier(bj)["sections"][0]
it1 = next(x for x in r0["dispositions"]["items"] if x["id"] == "angles_cadre:1")
bj["sections"][0]["justifs"] = {"angles_cadre:1": {"texte": "Barre de montage HA12 au plan F-12.", "empreinte": it1["empreinte"]}}
vd = ND.construire_sections(NP.resultats({"poutres": [bj]}))[0]["verifs"][-1]
chk("note · une observation justifiée s'écrit avec sa justification (« examinée et justifiée par l'ingénieur »)",
    any("examinée et justifiée par l'ingénieur : Barre de montage HA12" in k["texte"] for k in vd["verdicts"]), [k["texte"] for k in vd["verdicts"]])

# ---------------------------------------------------------------- les ÉTIQUETTES de la coupe restent DANS son cadre
# (retour du bureau, 11/2026) « Armature de peau : 2×1 Ø10 » sortait du panneau gris : l'échelle ne réservait pas la
# place du coude des lignes de rappel, et dès que la LARGEUR fixait l'échelle, toute la colonne d'étiquettes glissait de
# 34 pt vers la droite (de 20 à 30 pt hors du cadre). Chaque texte écrit par la coupe est mesuré, dans sa police et son
# corps réels, contre le bord droit du cadre ; des proportions où la largeur gouverne, d'autres où c'est la hauteur.
sortis, peaux = [], 0
for b, h in ((20, 50), (25, 50), (30, 50), (40, 60), (60, 70), (100, 50), (25, 90)):
    p = poutre_bureau([{"type": "etrier", "d": 10}, {"type": "etrier", "d": 8, "de": 2, "a": 3}], b=float(b), h=float(h))
    vues, _ = coupes_dessinees({"poutres": [p]})
    v = vues[0]
    peaux += sum(1 for t in v["textes"] if t[0].startswith("Armature de peau"))
    sortis += [(f"{b}×{h}", t[0], round(t[2] - v["bord"], 1)) for t in v["textes"] if t[2] > v["bord"] + 0.01]
chk("note · aucune étiquette de la coupe ne sort de son cadre (sept proportions, latérales et deux groupes d'étriers)",
    not sortis and peaux == 7, (sortis[:4], peaux))
# une étiquette un peu plus longue que la place (le garde-fou, jusqu'à 30 % de réduction du corps) : elle est réduite
# pour tenir dans le cadre, au lieu d'en sortir
LONGUE = "Armature de peau : 2×12 Ø10 (auto)"
vues, _ = coupes_dessinees({"poutres": [poutre_bureau([{"type": "etrier", "d": 10}], b=30.0)]},
                           retouche=lambda s_: s_["peau"].update(label=LONGUE))
t_ = next((t for t in vues[0]["textes"] if t[0] == LONGUE), None)
largeur_pleine = SEC.string_width(LONGUE, "Poppins-Medium", 6.4)
chk("note · une étiquette plus longue que la place est réduite pour tenir dans le cadre (garde-fou)",
    t_ is not None and t_[2] <= vues[0]["bord"] + 0.01 and t_[2] - t_[1] < largeur_pleine - 5, (t_, vues[0]["bord"], largeur_pleine))

# ---------------------------------------------------------------- une planche qui DÉBORDE se poursuit sur une page suivante
# (le propriétaire, 14/11/2026 : « il ne faut pas que tu me crées une troisième colonne qui est moche » — la poutre, la
# dalle et la prédalle ont la même planche, ``planche_suite`` du kit) : une section aux vérifications rallongées (trois
# d'entre elles recopiées) — deux pages, deux colonnes chacune, la seconde « (suite) », le sommaire compte ses pages.
# MUTATION : la suite ignorée (le kit d'avant) — la planche déborde, la note serait refusée : le contrôle rougit.
import tempfile  # noqa: E402
import ndc_pdf.styles as STY  # noqa: E402
vrai_cs, vrai_page, vrai_gl = ND.construire_sections, STY.Style._page_planche, STY.Style.garde_lignes
vues_p, gardes_p = [], []


def cs_long(planches):
    secs = vrai_cs(planches)
    v0 = secs[0]["verifs"]
    secs[0]["verifs"] = v0 + [dict(v, num=len(v0) + k + 1) for k, v in enumerate(v0[1:4])]
    return secs


def page_(self, d, doc, sec, ms, suite=False):
    C_, cols_ = vrai_page(self, d, doc, sec, ms, suite)
    vues_p.append((d, f"{sec['poutre']} — {sec['section']}" + (" (suite)" if suite else ""), len(cols_)))
    return C_, cols_


def gl_(self, d, doc, lignes, *a, **k):
    gardes_p.append((d, [lg.get("pages", 1) for lg in lignes]))
    return vrai_gl(self, d, doc, lignes, *a, **k)


fd_, chemin_ = tempfile.mkstemp(suffix=".pdf")
os.close(fd_)
p_long = {"poutres": [poutre_bureau([{"type": "etrier", "d": 10}])]}
ND.construire_sections, STY.Style._page_planche, STY.Style.garde_lignes = cs_long, page_, gl_
try:
    d_p = NP.document(p_long, {}, chemin_)
    STY.Style.planche_suite = property(lambda s_: False, lambda s_, v_: None)
    try:
        d_m = NP.document(p_long, {}, chemin_)
    finally:
        STY.Style.planche_suite = False
finally:
    ND.construire_sections, STY.Style._page_planche, STY.Style.garde_lignes = vrai_cs, vrai_page, vrai_gl
    os.remove(chemin_)
pages_p = [(t, n) for d0, t, n in vues_p if d0 is d_p]
garde_p = next(g for d0, g in gardes_p if d0 is d_p)
chk("note · une planche qui déborde se poursuit sur une page suivante — deux colonnes sur chaque page, la seconde "
    "« (suite) », le sommaire compte ses pages ; mutation — sans la suite, la planche déborde : le contrôle rougit",
    not d_p.warnings and [n for _, n in pages_p] == [2] * len(pages_p) and len(pages_p) >= 2
    and [t.endswith("(suite)") for t, _ in pages_p] == [False] + [True] * (len(pages_p) - 1)
    and garde_p == [len(pages_p)] and d_p.n == 1 + len(pages_p) and bool(d_m.warnings),
    (d_p.warnings, pages_p, garde_p, d_p.n, d_m.warnings))

# ---------------------------------------------------------------- ce que l'audit de l'ÉCRAN contrôlait de la note
# (28/12/2026, migration vers le seul site, étape 3) tests/test_poutre_audit.py pilotait l'écran Streamlit de la poutre et
# lisait la note sortie de son bouton (audit du 15/09/2026 : I-2, la formule du pas théorique se recalcule telle qu'elle est
# imprimée ; I-4, la note est compacte, aucune ligne clé-valeur ne répète un résultat). L'écran est retiré ; ces contrôles
# portaient sur la PLANCHE, que le site imprime par le même générateur : ils sont rejoués ici sur la note du site, sous leurs
# noms. (La comptabilité des contrôles du retrait les avait trouvés sans équivalent :
# docs/site/mesures/2026-12-27_retrait_streamlit.md, § G. C-1 — la famille la plus exigeante gouverne la hauteur — est un
# cas de la parité gelée du moteur, tests/test_poutre_moteur.py ; I-1 ne concernait que la case de l'écran.)
import re  # noqa: E402
import pymupdf  # noqa: E402

e_audit = cas((["b"], 30), (["h"], 60), (S0 + ["M_inf"], 180), (S0 + ["V"], 230), (S0 + ["inf", 0, "d"], 25))
fd_a, chemin_a = tempfile.mkstemp(suffix=".pdf")
os.close(fd_a)
d_audit = NP.document(e_audit, {"nom_projet": "Audit"}, chemin_a)
d_audit.save()
doc_audit = pymupdf.open(chemin_a)
chk("génération PDF sans exception", doc_audit.page_count == 2, doc_audit.page_count)
tp_a = doc_audit[1].get_text()
doc_audit.close()
os.remove(chemin_a)
m_a = re.search(r"sth\s*=\s*([\d,]+)\s*·\s*([\d,]+)\s*·\s*([\d,]+)\s*/\s*([\d,]+)\s*·\s*10\s*3\s*=\s*([\d,]+)\s*cm", tp_a)
chk("ligne « Pas théorique » lisible dans la note", m_a is not None, repr(tp_a[tp_a.find("Pas th"):tp_a.find("Pas th") + 80]))
if m_a:
    f_a = [float(x.replace(",", ".")) for x in m_a.groups()]
    calc_a, imprime_a = f_a[0] * f_a[1] * f_a[2] / (f_a[3] * 1e3), f_a[4]
    chk(f"I-2 : la formule imprimée reproduit le résultat imprimé ({calc_a:.2f} ≈ {imprime_a})", abs(calc_a - imprime_a) <= 0.1,
        f"{calc_a:.2f} vs {imprime_a}")
i_ha = tp_a.find("Vérification de la hauteur")
bloc_ha = tp_a[i_ha:i_ha + 260]
chk("I-4 : le critère « ≤/> h = … » tient dans la deuxième formule",
    i_ha >= 0 and re.search(r"hu,min \+ d1 = [\d,]+ \+ [\d,]+ = [\d,]+ cm\s*[≤>]\s*h\s*=\s*\d+ cm", bloc_ha) is not None, repr(bloc_ha[:200]))
chk("I-4 : plus de ligne clé-valeur « Hauteur minimale de la poutre » isolée", bloc_ha.count("Hauteur minimale de la poutre") == 1,
    bloc_ha.count("Hauteur minimale de la poutre"))
chk("I-4 : plus de lignes clé-valeur « Acier minimal » dans les blocs d'armatures", "Armatures" in tp_a and "Acier minimal" not in tp_a)
chk("I-4 : « Acier requis » ne subsiste que comme libellé de formule (2 blocs)", tp_a.count("Acier requis") == 2, tp_a.count("Acier requis"))
chk("la note ne déborde pas", not d_audit.warnings, d_audit.warnings)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
