# -*- coding: utf-8 -*-
"""Audit du 28/11/2026 — Générateur SAF et Rigidité du sol : les constats CORRIGÉS, une section par identifiant.

Chaque contrôle écrit dans son intitulé l'ANCIEN résultat et le NOUVEAU, sur un cas chiffré ; chacun rougit quand on retire sa
correction (36 mutations jouées sur une copie du dépôt, une section à la fois : ``test_audit_saf_sol.py <identifiant>``). Les
constats qui demandent un choix du bureau ne sont pas codés : ils sont écrits, avec leur effet mesuré, dans
docs/saf/GENERATEUR_SAF.md § 12 et docs/sol/RIGIDITE_SOL_MOTEUR.md § 8.

Les défauts NON CONSERVATIFS d'abord (SAFSOL-01, SAF-E01, SAF-E10 / SAFSOL-02), puis le reste.

    /usr/bin/python3.12 tests/test_audit_saf_sol.py [ID …]      (sans identifiant : toutes les sections)
"""
import base64
import copy
import html as H
import json
import os
import re
import subprocess
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import note_saf as NS  # noqa: E402
from api_web import routeur  # noqa: E402
from api_web import saf as M  # noqa: E402
from api_web import saf_resultat as SR  # noqa: E402
from api_web import saf_saisie as SS  # noqa: E402
from api_web import sol as SOL  # noqa: E402
from saf.fondation_grue import armatures as AR  # noqa: E402
from saf.fondation_grue import projet as PR  # noqa: E402
from saf.fondation_grue import scia as SC  # noqa: E402
from saf.fondation_grue import verification as V  # noqa: E402

OK, KO = [], []
FILTRE = [a for a in sys.argv[1:] if not a.startswith("-")]


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:600]}]" if info != "" and not cond else ""))


def section(ident):
    """La section ``ident`` est-elle jouée ? (toutes, sans filtre)"""
    joue = not FILTRE or ident in FILTRE
    if joue:
        print(f"== {ident}")
    return joue


def q(module="saf", **k):
    """Une requête au routeur, comme l'écran."""
    return json.loads(routeur.traiter(json.dumps(dict(module=module, **k))))


def mod(etat, chemin, valeur, module="saf", **k):
    r = q(module=module, action="modifier", etat=etat, chemin=[str(c) for c in chemin], valeur=valeur, **k)
    assert r["ok"], r.get("erreur")
    return r


def txt(h):
    """Un fragment de l'écran en texte (sans balises, espaces simples)."""
    return " ".join(H.unescape(re.sub(r"<[^>]+>", " ", h or "")).replace(" ", " ").replace("\xa0", " ").split())


def f0(r):
    return r["etat"]["fondations"][0]


def pdf_texte(etat):
    """Le texte de la note PDF (pdftotext), espaces simples."""
    r = q(action="telecharger", etat=etat, quoi="note_pdf", infos={"nom": "Audit", "date": "28/11/2026"})
    assert r["ok"], r.get("erreur")
    octets = base64.b64decode(r["fichier"]["base64"])
    t = subprocess.run(["pdftotext", "-", "-"], input=octets, capture_output=True, check=True).stdout.decode("utf-8")
    return " ".join(t.replace(" ", " ").replace("\xa0", " ").split())


def textes(x):
    """Tous les textes d'une structure (les planches de la note : paragraphes, verdicts, titres)."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from textes(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from textes(v)


def type_avec(**k):
    """La dalle type du cahier (api_web.saf._etat_type), des données changées."""
    e = M._etat_type()
    el = e["fondations"][0]
    for cle, v in k.items():
        if cle == "reactions_x":
            el["reactions"] = [{"nom": "", "P": [v * p for p in j["P"]]} for j in el["reactions"]]
        elif isinstance(v, dict):
            el[cle].update(v)
        else:
            el[cle] = v
    return M.normaliser(e)


def fer_de(etat):
    el = PR.lire(etat["fondations"][0])
    calc = M.calculer(el)
    return el, calc, M.armatures(el, calc)


# ================================================================== NON CONSERVATIFS
def safsol_01():
    """Une maille plus grossière que 0,20 m : M et V à d sous-estimés de 9 à 17 % — les armatures « À vérifier »."""
    if not section("SAFSOL-01"):
        return
    _, _, f40 = fer_de(type_avec(options={"maille": 0.40}))
    _, _, f20 = fer_de(type_avec())
    a40 = [t for t, n in f40["alertes"] if t.startswith("Maille")]
    chk("SAFSOL-01 dalle type, maille 0,40 m (BX1 M+ 60,4 au lieu de 70,0 kN·m à 0,10 m) : armatures « ok » sans alerte AVANT → "
        "« v » (à vérifier) avec l'alerte « Maille de 0,40 m, plus grossière que 0,20 m … » APRÈS ; maille 0,20 m : inchangé (« ok », "
        "aucune alerte de maille)",
        f40["etat"] == "v" and len(a40) == 1 and "0,40 m" in a40[0] and "0,20 m" in a40[0]
        and f20["etat"] == "ok" and not any(t.startswith("Maille") for t, _ in f20["alertes"]), (f40["etat"], f40["alertes"], f20["etat"]))
    # la bascule du verdict : réactions × 1,2, limite 2,0 kg/cm²
    base = type_avec(reactions_x=1.2, limite=2.0)
    r20 = mod(base, ["options", "maille"], "0,2")
    r25 = mod(base, ["options", "maille"], "0,25")
    chk("SAFSOL-01 réactions × 1,2, limite 2,0 kg/cm² : maille 0,25 m (V à d BX1 103,3 au lieu de 112,7 kN) — résumé « Conforme, "
        "attention 98 % » AVANT → « À vérifier » APRÈS ; maille 0,20 m : « Non conforme 107 % » (τ > τ_adm) inchangé",
        r25["resume"]["niveau"] == "v" and r25["resume"]["statut"] == "À vérifier" and "Maille de 0,25 m" in r25["resume"]["gouvernant"]
        and r20["resume"]["niveau"] == "r" and r20["resume"]["taux"] == 107, (r25["resume"], r20["resume"]))
    d = q(action="calculer", etat=type_avec())["donnees"]
    chk("SAFSOL-01 l'aide du champ Maille dit la borne des efforts (« 0,20 m pour les efforts et les armatures ») — AVANT : aucune aide",
        f"{C.fr(PR.MAILLE_EFFORTS_MAX, 2)} m pour les efforts" in H.unescape(d).replace("\xa0", " "), "")


def saf_e01():
    """Une valeur SCIA hors de 0,85 à 1,15 de celle du module : la note ne dit plus « Conforme »."""
    if not section("SAF-E01"):
        return
    e = type_avec(limite=3.0)
    r0 = q(action="calculer", etat=e)
    r1 = mod(e, ["scia", "bx_v"], "9,4")
    chk("SAF-E01 dalle type, limite 3 kg/cm², V à d SCIA = 9,4 kN (module 94,0 kN, r = 0,10) : résumé « Conforme 61 % » et carte "
        "« Armatures Conforme » AVANT → « À vérifier » APRÈS (référence sans SCIA : « Conforme 89 % », inchangée)",
        r0["resume"]["niveau"] == "p" and r0["resume"]["taux"] == 89
        and r1["resume"]["niveau"] == "v" and r1["resume"]["statut"] == "À vérifier" and "Armatures À vérifier" in txt(r1["resultat"])
        and "Armatures Conforme" not in txt(r1["resultat"]), (r0["resume"], r1["resume"]))
    el, calc, _ = fer_de(type_avec())
    ef = M.efforts(el, calc)
    mo = SC.module(ef)

    def etat_pour(f):
        e_ = dict(el, scia=dict(el["scia"], bx_m=mo["bx_m"] * f))
        e_["scia"]["base"] = SC.signature(e_)
        return AR.calculer(e_, calc["modele"], ef, SC.rapports(e_, ef, calc["par_k"]))["etat"]
    e084, e086 = etat_pour(0.84), etat_pour(0.86)
    chk("SAF-E01 côté moteur, dalle type : M+ SCIA = 0,84 × le module (alerte −16 %) — armatures « ok » AVANT → « v » APRÈS ; "
        "0,86 × (dans 0,85 à 1,15) : « ok », inchangé", e084 == "v" and e086 == "ok", (e084, e086))


def sol_court():
    """La note de sol du constat : B = L = 8 m, D = 1 m, la couche 3 retirée (profil de 6 m) — « À compléter », k = 7,51."""
    es = SOL.nouvel_etat()
    es = mod(es, ["B"], "8", module="sol")["etat"]
    es = mod(es, ["L"], "8", module="sol")["etat"]
    complet = copy.deepcopy(es)
    return mod(es, ["sondages", 0, "couches", 2, "-"], "1", module="sol")["etat"], complet


def saf_e10():
    """« Reprendre » une note de sol à compléter (k surestimé) ou un ordre de grandeur : l'écran et la note le disent."""
    if not section("SAF-E10"):
        return
    court, complet = sol_court()
    e12 = type_avec(limite=1.2)
    rc = mod(e12, ["sol", "reprise"], {"nom": "Sol court", "etat": court})
    rk = mod(e12, ["sol", "reprise"], {"nom": "Sol complet", "etat": complet})
    chk("SAF-E10 / SAFSOL-02 note de sol au profil de 6 m (« À compléter », k = 7,51 au lieu de 5,61 MN/m³ pour le profil complet), "
        "dalle type, limite 1,2 kg/cm² : « surestimé » absent de l'écran et résumé « Conforme 88 % » AVANT → sous « Repris de » et dans "
        "la carte SOL, « Profil trop court pour CPT01 : k est surestimé », résumé « À vérifier » APRÈS ; la note complète : aucune "
        "réserve, « Conforme 87 % » inchangé",
        [x["k"] for x in f0(rc)["sol"]["k"]] == [7.51] and "Profil trop court pour CPT01 : k est surestimé" in txt(rc["donnees"])
        and "k est surestimé" in txt(rc["resultat"]) and rc["resume"]["niveau"] == "v"
        and rk["resume"]["niveau"] == "p" and rk["resume"]["taux"] == 87 and "surestimé" not in txt(rk["donnees"] + rk["resultat"]),
        (rc["resume"], rk["resume"]))
    th = mod(SOL.nouvel_etat(), ["mode"], "theories", module="sol")["etat"]
    rt = mod(type_avec(limite=1.5), ["sol", "reprise"], {"nom": "Théories", "etat": th})
    chk("SAF-E10 / SAFSOL-02 note de sol en mode « Théories » (k = 18,71, « jamais la valeur retenue d'un projet »), limite 1,5 kg/cm² : "
        "reprise sans réserve et résumé « Conforme » AVANT → « ordre de grandeur » sous « Repris de », résumé « À vérifier » APRÈS",
        [x["k"] for x in f0(rt)["sol"]["k"]] == [18.71] and "ordre de grandeur" in txt(rt["donnees"]) and rt["resume"]["niveau"] == "v",
        rt["resume"])
    # une reprise enregistrée AVANT la correction (sa page n'a pas de « reserves ») : les messages graves de sa page suffisent
    vieux = copy.deepcopy(rc["etat"])
    for cle in ("reserves", "niveau", "statut"):
        vieux["fondations"][0]["sol"]["reprise"]["page"].pop(cle, None)
    rv = q(action="calculer", etat=vieux)
    # k retapé à la main : la valeur ne vient plus de la note, la réserve tombe
    rm = mod(rc["etat"], ["sol", "k", 0, "k"], "6")
    chk("SAF-E10 une reprise enregistrée avant le 28/11/2026 (page sans « reserves ») garde la réserve (« À vérifier ») ; k retapé à la "
        "main (6 MN/m³) : la valeur ne vient plus de la note, la réserve tombe",
        rv["resume"]["niveau"] == "v" and "k est surestimé" in txt(rv["donnees"]) and rm["resume"]["niveau"] != "v"
        and "k est surestimé" not in txt(rm["resultat"]), (rv["resume"], rm["resume"]))
    secs = NS.sections(rc["etat"])
    tous = " ".join(textes(secs))
    chk("SAF-E10 la note PDF : la réserve n'était que dans l'annexe AVANT → la page Sol la dit aussi (verdict orange « k repris de la "
        "note « Sol court » avec une réserve : … ») et la pastille dit « À vérifier » APRÈS",
        "k repris de la note « Sol court » avec une réserve" in tous and secs[0]["etat"] == "À vérifier", secs[0].get("etat"))


# ================================================================== LES AUTRES
def safsol_03():
    """L'équilibre compare la résultante au poids de dalle RÉELLEMENT appliqué (l'aire maillée)."""
    if not section("SAFSOL-03"):
        return
    for nom, som, mai, avant in (("quadrilatère", [[0, 0], [8.7, 0.9], [9.6, 9.1], [0.4, 8.3]], 0.5, "0,475 %"),
                                  ("pentagone", [[7.89, 9.72], [0.5, 2.81], [1.99, 0.63], [8.99, 1.05], [7.97, 2.4]], 0.2, "0,243 %")):
        e = M._avec(dalle={"forme": "contour", "sommets": som}, options={"maille": mai},
                    grue={"a": 2.5, "b": 2.5, "ex": 0.8, "ey": -1.0, "dmin": 0.0} if nom == "pentagone" else {})
        r = q(action="calculer", etat=e)
        el = PR.lire(f0(r))
        calc = M.calculer(el)
        s = SR.synthese(el, calc)
        qq = SR.equilibre_cas(el, calc, s)
        t = txt(r["resultat"])
        chk(f"SAFSOL-03 contour {nom}, maille {C.fr(mai, 2)} m (aire maillée ≠ aire réelle) : la ligne du cas à {avant}, rouge dans une "
            f"carte « Conforme » AVANT → écart < 0,0001 %, verte, la dalle écrite avec son aire maillée APRÈS",
            qq["ecart"] < 1e-6 and "aire maillée" in t and re.search(r"Équilibre Conforme Cas \S+ · k = [\d,]+ 0,00 %", t) is not None,
            (qq["ecart"], t[t.find("Équilibre"):][:200]))


def safsol_04():
    """Les refus dans l'unité de la saisie, avec leur contexte (SAFSOL-04, SAF-E08, SAF-E09)."""
    if not section("SAFSOL-04"):
        return
    T = M._etat_type()

    def msg(etat, ch, v):
        r = mod(etat, ch, v)
        return txt(C.esc(r["message"] or "")) if r["etat"] == etat else f"ACCEPTÉ ({r['message']})"
    kpa = mod(T, ["options", "unite"], "kpa")["etat"]
    mpa = mod(T, ["options", "unite"], "mpa")["etat"]
    cas = [
        ("unité kPa, limite 600", msg(kpa, ["limite"], "600"), "La limite doit être entre 0 et 5", "La limite doit être entre 0 (exclu) et 490,3 kPa"),
        ("unité MPa, limite 0,6", msg(mpa, ["limite"], "0,6"), "La limite doit être entre 0 et 5", "La limite doit être entre 0 (exclu) et 0,490 MPa"),
        ("kg/cm², limite 0", msg(T, ["limite"], "0"), "La limite doit être entre 0 et 5", "La limite doit être entre 0 (exclu) et 5,00 kg/cm²"),
        ("kg/cm², σ max SCIA 175", msg(T, ["scia", "sigma", "2"], "175"), "Σ max SCIA doit être entre 0 et 10000",
         "σ max SCIA doit être entre 0 et 101,97 kg/cm²"),
        ("enrobage 20 cm", msg(T, ["armatures", "enrobage"], "20"), "L'enrobage doit être entre 0,01 et 0,15", "L'enrobage doit être entre 1 et 15 cm"),
        ("k = 600", msg(T, ["sol", "k", 0, "k"], "600"), "K doit être entre 0 et 500", "La valeur de k doit être entre 0 (exclu) et 500 MN/m³"),
        ("k = 0", msg(T, ["sol", "k", 0, "k"], "0"), "K doit être entre 0 et 500", "La valeur de k doit être entre 0 (exclu) et 500 MN/m³"),
        ("k illisible", msg(T, ["sol", "k", 0, "k"], "abc"), "K : nombre illisible (« abc »)", "La valeur de k : nombre illisible (« abc »)"),
        ("e_x illisible", msg(T, ["grue", "ex"], "abc"), "E_x : nombre illisible (« abc »)", "e_x : nombre illisible (« abc »)"),
        ("C2x = 2", msg(T, ["options", "c2x"], "2"), "C2X doit être entre 0 et 1", "C2x doit être entre 0 et 1"),
    ]
    plat = mod(SOL.nouvel_etat(), ["mode"], "plat", module="sol")["etat"]
    cas.append(("« Reprendre » une note en mode plat (k = 300 000 MN/m³)", msg(T, ["sol", "reprise"], {"nom": "Plat", "etat": plat}),
                "K doit être entre 0 et 500", "La note « Plat » donne k = 300 000 MN/m³ : hors de la plage admise (au plus 500 MN/m³)"))
    for nom, lu, avant, apres in cas:
        chk(f"SAFSOL-04 / SAF-E08 / SAF-E09 {nom} : « {avant} » AVANT → « {apres} » APRÈS", lu == apres, lu)
    # une saisie DANS les bornes de l'unité choisie passe toujours
    r = mod(kpa, ["limite"], "490")
    chk("SAFSOL-04 unité kPa, limite 490 kPa (4,997 kg/cm²) : acceptée, avant comme après", r["message"] is None and abs(f0(r)["limite"] - 490 / V.KG_CM2) < 1e-9,
        r["message"])


def safsol_05():
    """La note écrit C2x ET C2y (une seule source avec l'écran)."""
    if not section("SAFSOL-05"):
        return
    e = mod(M._etat_type(), ["options", "c2y"], "0,3")["etat"]
    t = pdf_texte(e).replace(" ", "")
    chk("SAFSOL-05 C2y = 0,3·k : la note écrivait « Winkler, C2 = k × 0,1 » AVANT → « C2x = k × 0,1 · C2y = k × 0,3 » APRÈS (la phrase "
        "de l'écran)", "C2=k×0,1)" not in t and "C2x=k×0,1" in t and "C2y=k×0,3" in t, re.findall(r"Plaquemince.{0,120}", t)[:1])


def safsol_08():
    """L'espacement libre des renforts compte les barres du treillis posées dans le même lit."""
    if not section("SAFSOL-08"):
        return
    chk("SAFSOL-08 9 Ø12 sur 0,50 m dans un treillis Ø12/100 : espacement libre 43,6 mm (≥ 25, « ok ») AVANT → 23,7 mm avec les 5 "
        "barres du treillis (< 25 mm) APRÈS ; sans treillis, 43,6 mm : « ok » inchangé",
        not AR.espacement_ok(0.5, 9, 12, {"d": 12, "e": 100}) and AR.espacement_ok(0.5, 9, 12)
        and AR.espacement_ok(0.5, 9, 12, {"d": 12, "e": 150}), "")
    e = type_avec(reactions_x=4.5, dalle={"Lx": 10.0, "Ly": 10.0, "h": 1.0},
                  armatures={"inf": {"x": {"d": 12, "e": 100}, "y": {"d": 12, "e": 100}, "xy": False}, "renfort": 12})
    _, _, fer = fer_de(e)
    r1 = next(r for r in fer["renforts"] if r["rep"] == "R1")
    _, _, ft = fer_de(type_avec())
    chk("SAFSOL-08 dalle 10 × 10 × 1,00, réactions × 4,5, treillis bas Ø12/100, renfort Ø12 : R1 (9 Ø12 sur 0,50 m) « posé », sans "
        "alerte AVANT → « serré » et l'alerte « Renforts serrés » APRÈS ; la dalle type : aucun renfort serré, inchangé",
        (r1["n"], r1["d"]) == (9, 12) and r1["serre"] and any(t.startswith("Renforts serrés") for t, _ in fer["alertes"])
        and not any(r["serre"] for r in ft["renforts"]), (r1["n"], r1["serre"], fer["alertes"]))


def saf_e04():
    """Les messages de réussite partent en INFORMATION (C.Info), pas en refus."""
    if not section("SAF-E04"):
        return
    T = M._etat_type()
    rg = mod(T, ["carnet", "garder"], "1", carnet=[])
    rr = mod(rg["etat"], ["carnet", 0, "-"], "1", carnet=rg["carnet"])
    rc = mod(T, ["reactions", "coller", 0, 0], "1\t2\t3\t4\n5\t6\t7\t8")
    chk("SAF-E04 « Enregistrer », « retirer » une grue, coller 2 jeux : rendus en « message » (un refus, toast d'erreur) AVANT → en "
        "« info » APRÈS (« Grue « Châssis 6,00 × 6,00 m » enregistrée », « … retirée des grues enregistrées », « 2 jeux collés »)",
        # (lot DH, étape 4, reliquat 15 — le harnais SUIT : la dimension du nom est d'un tenant, l'insécable autour de « × »
        #  et devant l'unité ; avant « Châssis 6,00 × 6,00 m » à l'espace ordinaire)
        rg["message"] is None and rg.get("info") == "Grue « Châssis 6,00\u00a0×\u00a06,00\u00a0m » enregistrée"
        #  (le nom d'une grue ENREGISTRÉE est celui du carnet, dont les blancs sont normalisés : « retirée » le relit tel quel)
        and rr["message"] is None and rr.get("info") == "Grue « Châssis 6,00 × 6,00 m » retirée des grues enregistrées"
        and rc["message"] is None and rc.get("info") == "2 jeux collés", (rg["message"], rg.get("info"), rc["message"], rc.get("info")))


def saf_e05():
    """Un enrobage qui, avec les treillis, ne tient pas dans l'épaisseur est refusé."""
    if not section("SAF-E05"):
        return
    e = mod(M._etat_type(), ["dalle", "h"], "0,15")["etat"]
    r = mod(e, ["dalle", "h"], "0,10")
    r15 = mod(mod(M._etat_type(), ["dalle", "h"], "0,2")["etat"], ["armatures", "enrobage"], "15")
    chk("SAF-E05 h = 0,10 m, enrobage 5 cm, treillis Ø12 (2 × 5 cm + 4 × 12 mm = 14,8 cm) : accepté (d = −0,8 cm) AVANT → refusé "
        "« L'enrobage et les treillis des deux faces dépassent l'épaisseur de la dalle … », note intacte APRÈS ; h = 0,20 m, enrobage "
        "15 cm (d = −7,0 cm, 1 795 Ø12 par renfort à h = 0,10) : refusé de même ; h = 0,15 m, enrobage 5 cm : accepté",
        r["etat"] == e and "dépassent l'épaisseur de la dalle" in (r["message"] or "")
        and "dépassent l'épaisseur" in (r15["message"] or "") and f0(r15)["armatures"]["enrobage"] == 0.05
        and f0(q(action="calculer", etat=e))["dalle"]["h"] == 0.15, (r["message"], r15["message"]))
    # une note enregistrée AVANT (h = 0,10, enrobage 15 cm) s'ouvre ; ses armatures sont « non vérifiées », sans chiffre absurde
    vieux = copy.deepcopy(M._etat_type())
    vieux["fondations"][0]["dalle"]["h"] = 0.10
    vieux["fondations"][0]["armatures"]["enrobage"] = 0.15
    rv = q(action="calculer", etat=vieux)
    el, _, fer = fer_de(rv["etat"])
    chk("SAF-E05 une note enregistrée avec h = 0,10 m et un enrobage de 15 cm : d = −7,0 cm, m_Rd = 0,23 kN·m/m, 1 795 Ø12 AVANT → elle "
        "s'ouvre, ses armatures « non vérifiées » (l'enrobage et les treillis dépassent l'épaisseur), aucun renfort calculé APRÈS",
        rv["ok"] and fer["hors_domaine"] and "dépassent l'épaisseur" in fer["hors_domaine"] and not fer["renforts"] and fer["etat"] == "v",
        fer.get("hors_domaine"))


def saf_e06():
    """Une proposition de contour est liée à ses sommets : déplacer un sommet la retire."""
    if not section("SAF-E06"):
        return
    L = [[0, 0], [12, 0], [12, 7], [7, 7], [7, 12], [0, 12]]
    e = M._avec(dalle={"forme": "contour", "sommets": L}, grue={"chassis": "saisie", "a": 4.0, "b": 4.0, "ex": -2.5, "ey": -2.5},
                options={"h_min": 0.5, "h_max": 0.5})
    sel = q(action="selecteur", etat=e, role="proposer:0.5")
    assert sel["ok"], sel.get("erreur")
    g = mod(e, ["proposition", "garder"], "1")
    p0 = f0(g)["proposition"]
    s3 = mod(g["etat"], ["dalle", "sommet", "3"], [9.0, 9.0])
    ap = mod(g["etat"], ["proposition", "appliquer"], "0")
    an = mod(ap["etat"], ["proposition", "annuler"], "1")
    chk("SAF-E06 contour en L, proposition gardée (« contour +0,90 m ») puis le sommet 3 déplacé de (7 ; 7) à (9 ; 9), la boîte "
        "inchangée : proposition GARDÉE (« Appliquer » effaçait le sommet) AVANT → retirée APRÈS ; appliquer puis annuler sur le "
        "contour d'origine rend ses sommets (inchangé)",
        p0 is not None and f0(s3)["proposition"] is None and f0(s3)["dalle"]["sommets"][3] == [9.0, 9.0]
        and f0(ap)["proposition"] is not None and f0(ap)["dalle"]["sommets"] != f0(g)["dalle"]["sommets"]
        and f0(an)["dalle"]["sommets"] == f0(g)["dalle"]["sommets"], (p0 is not None, f0(s3)["proposition"] is None))
    # le cache de « Proposer » suit le contour : la ligne n'est plus celle de l'ancien contour
    sig_avant = M._signature_proposition(PR.lire(f0(g)))
    sig_apres = M._signature_proposition(PR.lire(f0(s3)))
    chk("SAF-E06 la clé du cache de « Proposer » : la même pour les deux contours AVANT (la ligne de l'ancien rendue en 0,00 s) → "
        "différente APRÈS", sig_avant != sig_apres, "")


def saf_e07():
    """La mémoire du calcul est bornée, pas seulement le nombre de nœuds."""
    if not section("SAF-E07"):
        return
    m16 = PR.modele(PR.lire(dict(M._etat_type()["fondations"][0], dalle=dict(M._etat_type()["fondations"][0]["dalle"], Lx=16.0, Ly=16.0),
                                 options=dict(M._etat_type()["fondations"][0]["options"], maille=0.10))))
    try:
        V.dalle(m16, 10.0, 1.0, 1.0)
        leve = None
    except ValueError as e:
        leve = str(e)
    chk(f"SAF-E07 dalle 16 × 16 m, maille 0,10 m (25 921 nœuds, sous NOEUDS_MAX) : construite AVANT (0,9 Go, 8 s pour un k) → refusée "
        f"APRÈS (« la maille du calcul est trop fine… », {C.fr(V.octets_prevus(16.0, 16.0, 0.10) / 1e6, 0)} Mo prévus > "
        f"{C.fr(V.MEMOIRE_MAX / 1e6, 0)} Mo) ; 12 × 12 m à 0,10 m ({C.fr(V.octets_prevus(12.0, 12.0, 0.10) / 1e6, 0)} Mo) et la dalle "
        f"type passent", leve is not None and "trop fine" in leve and V.octets_prevus(12.0, 12.0, 0.10) <= V.MEMOIRE_MAX
        and V.octets_prevus(8.0, 8.0, 0.20) <= V.MEMOIRE_MAX, leve)
    # une MemoryError (le navigateur) n'est plus une exception brute : le calcul est « impossible », avec sa raison
    vrai = V.par_k

    def plein(*a, **k):
        raise MemoryError("plus de mémoire")
    M.V.par_k = plein
    try:
        e = type_avec(dalle={"Lx": 8.35})
        r = q(action="calculer", etat=e)
    finally:
        M.V.par_k = vrai
    chk("SAF-E07 une MemoryError pendant le calcul : « MemoryError : … » (ok False) AVANT → calcul impossible avec sa raison, la note "
        "s'affiche APRÈS", r["ok"] and r["resume"]["niveau"] == "x", r.get("erreur") or r.get("resume"))


def saf_e11():
    if not section("SAF-E11"):
        return
    T = M._etat_type()
    r = q(action="modifier", etat=T, chemin=["grue", "plots", "type"], valeur=[1, 2])
    chk("SAF-E11 type de plot = [1, 2] (requête forgée) : « TypeError : unhashable type: 'list' » (ok False) AVANT → refus « Plots : "
        "aucun, préfabriqués ou coulés en place », note intacte APRÈS",
        r["ok"] and r["message"] == "Plots : aucun, préfabriqués ou coulés en place" and r["etat"] == T, r.get("erreur") or r.get("message"))


def saf_e12():
    if not section("SAF-E12"):
        return
    e = M._etat_type()
    el = PR.lire(e["fondations"][0])
    calc = M.calculer(el)
    s = dict(SR.synthese(el, calc), equilibre=SR.ECART_EQUILIBRE)          # un écart forgé, juste au seuil
    ecran = SR._carte_equilibre(el, calc, s)
    from api_web.note_saf import Planche
    note = NS.page_sol(el, calc, s, {"poutre": "", "beton": "", "acier": "", "etat": "", "couleur": "", "fondation": ""}, Planche())
    v = [x for x in note["verifs"] if x.get("titre") == "σ moyen, équilibre, contrôles"][0]["verdicts"]
    ve = next(x for x in v if x["texte"].startswith("Écart le plus grand"))
    chk("SAF-E12 un écart d'équilibre de 0,1 % tout juste : l'écran « Non conforme » (<) et la note « OK » (≤) AVANT → les deux "
        "« Non conforme » APRÈS (un seul comparateur, SR.equilibre_ok) ; V.EQUILIBRE (0,01 %, lue nulle part) retirée",
        "Non conforme" in txt(ecran) and ve["etat"] == "ko" and not SR.equilibre_ok(1e-3) and SR.equilibre_ok(9.99e-4)
        and not hasattr(V, "EQUILIBRE"), (txt(ecran)[:80], ve))


def saf_e13():
    if not section("SAF-E13"):
        return
    r = q(action="calculer", etat=M._etat_type())
    t = txt(r["resultat"])
    chk("SAF-E13 dalle type (16 cas, 5 k) : « sur 80 cas et 5 k » AVANT → « sur 16 cas × 5 k (80 calculs) » APRÈS",
        "sur 16 cas × 5 k (80 calculs)" in t and "80 cas et 5 k" not in t, t[t.find("Écart le plus grand"):][:120])


def saf_e14():
    if not section("SAF-E14"):
        return
    e0 = M.nouvel_etat()
    for i in range(4):
        e0 = mod(e0, ["reactions", 0, "P", i], "0")["etat"]
    r = q(action="calculer", etat=e0)
    x = q(action="telecharger", etat=e0, quoi="saf")
    n = q(action="nouveau")
    xn = q(action="telecharger", etat=n["etat"], quoi="saf")
    note = " ".join(textes(NS.sections(r["etat"])))
    chk("SAF-E14 un jeu (0 ; 0 ; 0 ; 0) : « réactions à saisir » (écran et note), « aucun jeu de réactions complet », bloc 2 « 1 jeu » "
        "AVANT → « réactions toutes nulles », « les réactions saisies sont toutes nulles » (export et note), « réactions nulles » APRÈS ; "
        "une note neuve : « réactions à saisir », « aucun jeu de réactions complet », inchangé",
        "réactions toutes nulles" in r["resume"]["gouvernant"] and "les réactions saisies sont toutes nulles" in (x.get("erreur") or "")
        and "réactions nulles" in txt(r["donnees"]) and "1 jeu" not in txt(r["donnees"])
        and "les réactions saisies sont toutes nulles" in note and "réactions sont à saisir" not in note
        and "réactions à saisir" in n["resume"]["gouvernant"] and "aucun jeu de réactions complet" in (xn.get("erreur") or ""),
        (r["resume"]["gouvernant"], x.get("erreur")))


def saf_e15():
    if not section("SAF-E15"):
        return
    e = mod(M._etat_type(), ["sol", "reprise"], {"nom": "Sol essai", "etat": SOL._etat_deux_sondages()})["etat"]
    t = pdf_texte(e)
    chk("SAF-E15 l'annexe sol de la note : « k = q_net / w · paramètre de sol C1z » (tiret bas) AVANT → indices composés, plus de "
        "« q_net » ni de « C1z » dans le texte APRÈS", "q_net" not in t and "paramètre de sol C1z" not in t and "paramètre de sol" in t,
        re.findall(r".{20}paramètre de sol.{8}", t)[:1])


def sol_e01():
    if not section("SOL-E01"):
        return
    r = mod(SOL.nouvel_etat(), ["mode"], "theories", module="sol")
    t = txt(r["resultat"])
    chk("SOL-E01 mode Théories : « ⚠ contrainte supposée uniforme — biaisée · biaisée » AVANT → « … — biaisée » une seule fois APRÈS",
        "biaisée · biaisée" not in t and t.count("uniforme — biaisée") == 1, t[t.find("Ancienne"):][:120])


def sol_e02():
    if not section("SOL-E02"):
        return
    e = SOL.nouvel_etat()
    cas = [(["B"], "0", "Saisie refusée : Largeur B = 0 refusé : au moins 0,2 (borne de l'écran Streamlit, qui ramène la saisie à la borne "
                        "sans le dire)", "Saisie refusée : Largeur B : au moins 0,2 (saisi : 0)"),
           (["sondages", 0, "couches", 9, "h"], "1", "Saisie refusée : list index out of range", "Saisie refusée : sondage ou couche inconnu"),
           (["mode"], ["a"], "Saisie refusée : unhashable type: 'list'", "Saisie refusée : valeur illisible")]
    for ch, v, avant, apres in cas:
        r = mod(e, ch, v, module="sol")
        chk(f"SOL-E02 {'/'.join(map(str, ch))} = {v!r} : « {avant[:70]}… » AVANT → « {apres} » APRÈS, note intacte",
            r["message"] == apres and r["etat"] == e, r["message"])


SECTIONS = (safsol_01, saf_e01, saf_e10, safsol_03, safsol_04, safsol_05, safsol_08, saf_e04, saf_e05, saf_e06, saf_e07, saf_e11, saf_e12,
            saf_e13, saf_e14, saf_e15, sol_e01, sol_e02)


def main():
    for f in SECTIONS:
        try:
            f()
        except Exception as e:  # noqa: BLE001 — une section qui plante est un échec nommé, les autres se jouent
            chk(f"{f.__name__} : la section va au bout", False, f"{type(e).__name__} : {e}")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom[:170], "|", str(info)[:400])
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
