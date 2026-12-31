# -*- coding: utf-8 -*-
"""LES NOMBRES DES SOUDURES À LA FRANÇAISE, À LA SOURCE (lot DH, étape 3, P7 — plan K4.1 ; décision du bureau du
17/12/2026).

Le moteur des soudures composait ses textes au point (« direction (1.00 ; 0.00), M_x = 1.00 kN·m », « gorge 2.5 mm »,
« 37.5 mm en commun ») et l'écran les rattrapait après coup (``api_web.soudures.texte_fr``) — la note, elle, les
imprimait au point. Désormais le moteur écrit ses nombres à la française AU MOMENT où il compose
(``acier/soudures/affichage.py`` : ``nombre``, ``saisie``, ``ecart``, ``signee`` — et ``signe``, la seule fonction qui
pose « − »). ``texte_fr`` reste le FILET de la carte ; ce contrôle exige qu'il n'ait plus rien à rattraper :
``texte_fr(t) == t`` pour chaque message et chaque contrôle du moteur (``anglais``) —
1. l'écriture elle-même (``affichage``) : le signe, la saisie, l'écart à une limite, la composante signée ;
2. les cas du ROUTEUR (tests/reference_refonte/cas.py, l'état de chaque pas) et les états PROVOQUÉS de la garde du point
   (tests/test_point_decimal.py : ``PROVOQUES`` et ``soudures_provoquees``) ;
3. la RECETTE (tests/test_soudures_recette.py : chaque résultat qu'elle calcule) et le CORPUS des notes (les cas et les
   tirages des soudures de tests/test_note_a3_substitutions.py) : ces deux suites appellent ``anglais`` sur leurs résultats ;
4. l'ÉCHO d'une saisie (site/web/js/soudures.js, ``texteEcho``), joué par node : « 2.5 » → « 2,5 », « -1.5 » → « −1,5 ».

MUTATIONS (jouées ici, à chaque passage) : un résultat du moteur remis au point (``affichage.F`` à l'anglaise) → rouge ;
une saisie remise au point (``affichage.nb``) → rouge ; le signe d'avant (le trait d'union) → rouge ; l'écho d'avant
(« 2.5 » laissé tel quel) → rouge.

    /usr/bin/python3.12 tests/test_soudures_francais.py
"""
import copy
import importlib.util
import json
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:3000].replace("\n", "\n        | ")))


# ====================================================================== la règle (une fonction, que la recette et le corpus appellent)
def textes(res) -> list:
    """Les textes que le moteur compose pour un cas : ses messages, ses contrôles (le texte et sa forme courte), le refus
    des deux plats."""
    out = [m for m in (res or {}).get("messages") or [] if isinstance(m, str)]
    for c in (res or {}).get("controles") or []:
        out += [t for t in (c.get("texte"), c.get("court")) if isinstance(t, str)]
    dp = (res or {}).get("deux_plats") or {}
    if isinstance(dp, dict) and isinstance(dp.get("refus"), str):
        out.append(dp["refus"])
    return out


def anglais(resultats) -> list:
    """[(texte, ce que texte_fr en fait)] : chaque texte du moteur que le filet de la carte (``texte_fr``) changerait encore
    — un nombre au point. Vide : tout est déjà à la française."""
    from api_web import soudures as S
    out = []
    for res in resultats:
        for t in textes(res):
            if S.SR.texte_fr(t) != t:
                out.append((t, S.SR.texte_fr(t)))
    return out


def verifier_tous(etat) -> list:
    """Les résultats du moteur pour chaque cas d'un état (``etat.verifier``)."""
    from acier.soudures import etat as ET
    return [ET.verifier(copy.deepcopy(c)) for c in (etat or {}).get("cas") or []]


# ====================================================================== 1. l'écriture (affichage)
def _ecriture():
    from acier.soudures import affichage as A
    cas = [(A.signe("-1,50"), "−1,50"), (A.signe("-0,00"), "0,00"), (A.signe("2,5"), "2,5"), (A.signe("—"), "—"),
           (A.nombre(-1.5, 2), "−1,50"), (A.nombre(1.0, 2), "1,00"), (A.nombre(-1e-9, 2), "0,00"), (A.nombre(98.1, 1), "98,1"),
           # (lot DH, étape 5, S3 point 7 — décision du bureau du 23/12/2026) une petite valeur calculée garde trois chiffres
           # utiles : « 0,07 » pour 0,0675 perdait 3,7 % ; l'écriture s'arrête quand elle est exacte (« 0,20 », « −0,004 »)
           (A.nombre(0.0675, 2), "0,0675"), (A.nombre(0.825, 2), "0,825"), (A.nombre(12.345, 2), "12,35"), (A.nombre(0.2, 2), "0,20"),
           (A.nombre(-0.004, 2), "−0,004"), (A.nombre(0.51429, 2), "0,514"), (A.effort(0.0675, 2), "0,0675"),
           (A.effort(80.125, 1), "80,125"), (A.effort(70.7107, 2), "70,71"), (A.signee(0.0675), "+0,0675"),
           # un taux garde SA règle : une décimale (deux au seuil), jamais trois chiffres utiles
           (A.taux_texte(0.0067), "0,7 %"), (A.taux_texte(0.0004), "0,0 %"), (A.taux_texte(0.9996), "99,96 %"),
           # (S3 point 7 bis) une valeur CALCULÉE comparée à une limite : au dixième, plus pour dire sa relation à la limite
           (A.ecart(75.66371, 128.4), "75,7"), (A.ecart(127.96371, 128.0), "127,96"), (A.ecart(128.04371, 128.0), "128,04"),
           (A.saisie(37.5), "37,5"), (A.saisie(100.125), "100,125"), (A.saisie(-20.0), "−20"), (A.saisie(6.0), "6"),
           (A.ecart(29.996, 30.0), "29,996"), (A.ecart(27.5, 30.0), "27,5"), (A.ecart(30.0, 30.0), "30"),
           (A.ecart(2.125, 3.0), "2,125"), (A.ecart(30.0004, 30.0), "30,0004"),
           # (constat de relecture du 18/12/2026) six décimales ne départagent pas une gorge tapée 2,9999999 de 3 : jamais
           # « 3,000000 mm < 3 mm » — les décimales qui les départagent
           (A.ecart(2.9999999, 3.0), "2,9999999"), (A.ecart(29.99999995, 30.0), "29,9999999"),
           # (lot DH, étape 4, reliquat 49) six décimales qui départagent suffisent — jamais un zéro de trop (« 2,9999990 ») ;
           # un zéro signé (−1e-7 contre 0) se départage aussi ; 2,9999995 s'écrit à six décimales, qui le départagent
           (A.ecart(2.999999, 3.0), "2,999999"), (A.ecart(-1e-7, 0.0), "−0,0000001"), (A.ecart(2.9999995, 3.0), "2,999999"),
           (A.signee(5.5), "+5,5"), (A.signee(-3.25), "−3,25"), (A.signee(9.0), "+9")]
    faux = [(i, vu, att) for i, (vu, att) in enumerate(cas) if vu != att]
    chk("l'écriture du moteur des soudures (affichage) : le signe « − » posé une fois, jamais « −0 » ; une saisie telle que "
        "tapée ; une valeur comparée jamais écrite égale à sa limite (« 29,996 » contre 30) ; une composante signée",
        not faux, faux)
    # (reliquat 49) les deux mutations : l'ancienne condition (e ≠ F(x, 6)) écrit « 2,9999990 » ; sans la boucle des
    # décimales, −1e-7 contre 0 s'écrit « −0,000000 » — une valeur écrite égale à sa limite
    def ancienne(x, limite):
        s_ = A.saisie(x)
        if x == limite or s_ != A.saisie(limite):
            return s_
        e = A.signe(A.f_ecart(x, limite))
        if e.replace("−", "-") != A.F(limite, 6) and e.replace("−", "-") != A.F(x, 6):
            return e
        for n in range(7, A.DECIMALES_ECART + 1):
            if A.F(x, n) != A.F(limite, n):
                return A.signe(A.F(x, n))
        return e

    def sans_boucle(x, limite):
        s_ = A.saisie(x)
        if x == limite or s_ != A.saisie(limite):
            return s_
        return A.signe(A.f_ecart(x, limite))
    chk("reliquat 49 — mutations : l'ancienne condition écrit « 2,9999990 » pour 2,999999 contre 3 (rouge) ; sans la boucle des "
        "décimales, −1e-7 contre 0 s'écrit « −0,000000 », égal à sa limite (rouge)",
        ancienne(2.999999, 3.0) == "2,9999990" and sans_boucle(-1e-7, 0.0) in ("−0,000000", "0,000000"),
        (ancienne(2.999999, 3.0), sans_boucle(-1e-7, 0.0)))


# ====================================================================== 2. le routeur et les états provoqués
def _suite_point():
    spec = importlib.util.spec_from_file_location("suite_point_decimal_fr", os.path.join(RACINE, "tests", "test_point_decimal.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def resultats_routeur() -> list:
    """Les résultats du moteur pour l'état de CHAQUE pas des cas des soudures du routeur, et pour les états provoqués de la
    garde du point (``PROVOQUES`` des soudures, ``soudures_provoquees``, la note abîmée)."""
    from outils_gardes import rejeu as RJ
    M = RJ.cas_reference()
    out = []
    for case in M.CAS.get("soudures", []):
        etat = None
        for q in case["pas"]:
            q = copy.deepcopy(q)
            if "etat" not in q and q.get("action") != "nouveau" and etat is not None:
                q["etat"] = etat
            rep = RJ.req("soudures", q)
            if not rep.get("ok"):
                break
            etat = rep.get("etat", etat)
            out += verifier_tous(etat)
    P = _suite_point()
    for cle, depart, chemin, valeur, _quoi in P.PROVOQUES:
        if cle != "soudures":
            continue
        etat = (RJ.req(cle, {"action": "nouveau"})["etat"] if depart is None else
                RJ.rejouer(cle, next(c for c in M.CAS[cle] if c["nom"] == depart)["pas"])[0])
        for ch_, v_ in (chemin if valeur is None else [(chemin, valeur)]):
            r = RJ.req(cle, {"action": "modifier", "etat": etat, "chemin": ch_, "valeur": v_})
            if not r.get("ok") or r.get("message"):
                break
            etat = r.get("etat", etat)
        out += verifier_tous(etat)
    for _quoi, etat in P.soudures_provoquees():
        out += verifier_tous(etat)
    return out


def refus_provoques() -> list:
    """Les refus d'une note abîmée (``api_web.soudures.controler_cas``) : ils répètent la valeur lue."""
    from acier.soudures import etat as ET
    from api_web import soudures as S
    out = []
    P = _suite_point()
    for _quoi, etat in P.soudures_provoquees():
        try:
            S.controler_cas(ET.cas_actif(etat))
        except ValueError as e:
            out.append(str(e))
    abimee = S.nouvel_etat()
    S.modifier(abimee, ["config"], "C1")
    ET.cas_actif(abimee)["methode"]["g"] = 9.8
    try:
        S.controler_cas(ET.cas_actif(abimee))
    except ValueError as e:
        out.append(str(e))
    return out


# ====================================================================== 4. l'écho d'une saisie (node)
SOUDURES_JS = os.path.join(RACINE, "site", "web", "js", "soudures.js")
FINE = "\u202f"                   # l'espace fine insécable des milliers (ECHO_ESPACE)
ECHOS = [("2,5", "2,5"), ("2.5", "2,5"), ("-1.5", "−1,5"), ("−3,5", "−3,5"), ("1500.25", f"1{FINE}500,25"), ("12345", f"12{FINE}345"),
         ("-", "−"), ("", ""), ("abc", "abc")]


def _echo_js(source_fonction: str) -> dict:
    """{saisie: écho} de ``texteEcho`` (son texte, isolé du module : ses imports ne sont pas chargés), joué par node."""
    prog = (source_fonction + "\nconst E = " + json.dumps([e for e, _ in ECHOS]) + ";\n"
            "console.log(JSON.stringify(Object.fromEntries(E.map((s) => [s, texteEcho(s)]))));\n")
    p = subprocess.run(["node", "--input-type=module", "-e", prog], capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        return {"erreur": p.stderr[-400:]}
    return json.loads(p.stdout)


def _fonction_echo() -> str:
    with open(SOUDURES_JS, encoding="utf-8") as f:
        src = f.read()
    esp = re.search(r"^const ECHO_ESPACE = [^;\n]*;", src, re.M).group(0)
    fn = re.search(r"^export function texteEcho\(brut\) \{.*?^\}", src, re.M | re.S).group(0).replace("export ", "", 1)
    return esp + "\n" + fn


def _echos(vu: dict) -> list:
    return [(e, vu.get(e), att) for e, att in ECHOS if vu.get(e) != att]


# ====================================================================== la suite
def main() -> int:
    from acier.soudures import affichage as AFF
    from api_web import soudures as S
    print("=== 1. L'écriture du moteur des soudures (affichage) ===")
    _ecriture()
    print("=== 2. Les messages et contrôles du moteur : routeur, états provoqués, refus d'une note abîmée ===")
    res = resultats_routeur()
    ang = anglais(res)
    chk(f"chaque message et contrôle du moteur, sur {len(res)} résultats (les cas du routeur pas à pas et les états "
        f"provoqués), est déjà à la française : texte_fr n'y change rien", res and not ang, ang[:12])
    refus = refus_provoques()
    faux = [r for r in refus if S.SR.texte_fr(r) != r or "{" in r]
    chk(f"les refus d'une note abîmée répètent la valeur lue à la française ({len(refus)} refus : g = 9,8 ; γM2 = 0,95 ; "
        "tronçons n = 1,5) — jamais la valeur Python (« 9.8 », « {'n': 1.5, … } »)", len(refus) == 3 and not faux, (refus, faux))
    print("=== 4. L'écho d'une saisie (site/web/js/soudures.js, joué par node) ===")
    src = _fonction_echo()
    vu = _echo_js(src)
    chk("texteEcho écrit « , » pour « . » et « − » pour « - » (« 2.5 » → « 2,5 », « -1.5 » → « −1,5 ») ; les milliers "
        "en espace fine ; un texte qui n'est pas un nombre reste tel quel", not _echos(vu), (vu, _echos(vu)))
    print("=== 5. Mutations ===")
    cas_msg = []
    for cfg, params, methode in (("C1", {"a": 2.5}, {}), ("C3", {}, {"mode": "els"}), ("C3", {"troncons": {"n": 3, "l": 37.5}}, {}),
                                 ("C7", {"penetration": "pleine"}, {"mode": "els"})):
        e = S.nouvel_etat()
        S.modifier(e, ["config"], cfg)
        from acier.soudures import etat as ET
        c = ET.cas_actif(e)
        c["params"].update(params)
        c["methode"].update(methode)
        cas_msg.append(copy.deepcopy(e))
    base = [r for e in cas_msg for r in verifier_tous(e)]
    chk("les cas des mutations (gorge 2,5, ELS, tronçons de 37,5 mm, pleine pénétration en service) : à la française sans "
        "mutation", not anglais(base), anglais(base)[:4])
    F0, nb0, signe0 = AFF.F, AFF.nb, AFF.signe
    try:
        AFF.F = lambda x, n=1: f"{x:.{n}f}"
        m1 = anglais([r for e in cas_msg for r in verifier_tous(e)])
        AFF.F = F0
        AFF.nb = lambda x, dec=3: f"{x:g}"
        m2 = anglais([r for e in cas_msg for r in verifier_tous(e)])
        AFF.nb = nb0
        AFF.signe = lambda s: s
        from acier.soudures import groupe as GR
        refus_axe = GR._refus_axe((1.0, 0.0), -1.5e6, 1.0)
        m3 = [refus_axe] if "M_x = -1,50 kN·m" in refus_axe else []
    finally:
        AFF.F, AFF.nb, AFF.signe = F0, nb0, signe0
    chk("mutation : un RÉSULTAT du moteur remis au point (affichage.F à l'anglaise) → des messages au point (« 98.1 N/mm² »)",
        len(m1) > 0, m1[:2])
    chk("mutation : une SAISIE remise au point (affichage.nb à l'anglaise) → des messages au point (« a = 2.5 »)", len(m2) > 0, m2[:2])
    chk("mutation : le signe d'avant (affichage.signe sans « − ») → « M_x = -1,50 kN·m » revient", len(m3) > 0, m3[:2])
    ancien = src.replace("/^([-−]?)(\\d*)([.,]?\\d*)$/", "/^(-?)(\\d*)(,?\\d*)$/").replace('${m[3].replace(".", ",")}', "${m[3]}")
    chk("mutation : l'écho d'avant (« 2.5 » laissé tel quel) → rouge", ancien != src and bool(_echos(_echo_js(ancien))),
        _echos(_echo_js(ancien))[:3])
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom)
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
