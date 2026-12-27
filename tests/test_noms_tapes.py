# -*- coding: utf-8 -*-
"""Un texte TAPÉ se lit comme il a été tapé (27/12/2026, réunion de l'étape 5).

Depuis l'étape 5, l'écran écrit les symboles du moteur avec leur indice (« N_Ed » : N et son indice Ed — ``commun.symb_math``). Un nom
que l'utilisateur tape — une poutre « POUTRE_B12 », un sondage, un objectif, un cas de grue — n'est pas un symbole : il se lit tel
quel. Le défaut a été trouvé à l'ŒIL, sur une photo de l'état final (le bloc « Note entière » du taux d'armature, où le nom d'une
poutre se lisait « POUTRE » et un indice) : aucun contrôle ne le voyait, et la version en ligne écrivait le nom tel quel.

1. Le BALAYAGE : chaque module du registre, sa note neuve (un élément de plus quand le module sait en ajouter : la « Note entière »
   paraît à deux poutres). Chaque champ de TEXTE que l'écran donne à taper (``data-sorte="texte"``) reçoit un nom à tiret bas, par
   l'action « modifier », comme l'écran. Rien de ce que le module rend — résultat, données, vues, fenêtres — ne porte ce nom avec
   un indice ;
2. les BRIQUES : ``symb_math(s, noms)``, ``ligne_verif(…, noms=)``, ``etabli_compact.entete(…, noms=)`` — un nom cité se lit tel quel,
   les symboles du moteur à côté de lui gardent leur indice, et sans ``noms`` la sortie est celle d'avant, à l'octet près ;
3. le REFUS : ce qu'il CITE entre guillemets — la saisie refusée — n'est ni indexé ni renommé (``commun.refus`` pour le routeur,
   ``commun.refus_html`` : la règle que le bandeau de la page copie, js/commun.js — tests/test_site_js.py les lie) ;
4. des MUTATIONS : sans ``noms``, sans la règle des citations, la suite rougit.

    python3 tests/test_noms_tapes.py
"""
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.chdir(RACINE)
from api_web import commun as C  # noqa: E402
from api_web import etabli_compact as E  # noqa: E402
from api_web import registre, routeur as R  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:500]}"))


def appeler(**q):
    return json.loads(R.traiter(json.dumps(q)))


# ================================================================ 1. le balayage
INDEXE = re.compile(r"[A-Z]<sub>B12</sub>")                  # « NOMA_B12 » lu « NOMA » et son indice
TEL_QUEL = re.compile(r"NOM[A-Z]_B12")
BALISE = re.compile(r"<(?:input|textarea)\b[^>]*>")


def textes(x, chemin=""):
    if isinstance(x, str):
        yield chemin, x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from textes(v, f"{chemin}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from textes(v, f"{chemin}/{i}")


def champs(rep):
    """Les chemins des champs de TEXTE que la réponse donne à taper."""
    out = []
    for _c, t in textes({k: v for k, v in rep.items() if k != "etat"}):
        for b in BALISE.findall(t):
            m = re.search(r'data-chemin="([^"]*)"', b)
            if 'data-sorte="texte"' in b and m and m.group(1) not in out:
                out.append(m.group(1).replace("&quot;", '"').replace("&amp;", "&"))
    return out


def balayer(module):
    """{"tapes": les champs que le module a pris, "tel_quel": les lectures du nom tel quel, "indexes": [(lieu, extrait)]} — ou
    {"panne": …}."""
    rep = appeler(module=module, action="nouveau")
    if not rep.get("ok"):
        return {"panne": f"note neuve refusée : {rep.get('erreur')}"}
    etat = rep["etat"]
    for action in ("dupliquer", "ajouter"):
        r2 = appeler(module=module, action=action, etat=etat, index=0)
        if r2.get("ok"):
            etat, rep = r2["etat"], r2
            break
    tapes, refuses = [], []
    for _tour in range(3):                                    # (un champ peut en faire paraître d'autres)
        nouveaux = [c for c in champs(rep) if c not in tapes and c not in refuses]
        if not nouveaux:
            break
        for c in nouveaux:
            r2 = appeler(module=module, action="modifier", etat=etat, chemin=c.split("/"), valeur=f"NOM{chr(65 + len(tapes) % 26)}_B12")
            if r2.get("ok") and not r2.get("message"):
                etat, rep = r2["etat"], r2
                tapes.append(c)
            else:
                refuses.append(c)
                etat = r2["etat"] if r2.get("ok") else etat
    rep = appeler(module=module, action="calculer", etat=etat)
    if not rep.get("ok"):
        return {"panne": f"calcul refusé : {rep.get('erreur')}"}
    rep.pop("etat", None)
    indexes, tel_quel = [], 0
    for chemin, t in textes(rep):
        tel_quel += len(TEL_QUEL.findall(t))
        indexes += [(re.sub(r"/\d+", "/*", chemin), re.sub(r"\s+", " ", t[max(0, m.start() - 90):m.end() + 20])) for m in INDEXE.finditer(t)]
    return {"tapes": tapes, "tel_quel": tel_quel, "indexes": indexes}


MODULES = sorted(registre.cles())
VUS = {m: balayer(m) for m in MODULES}
_pannes = {m: v["panne"] for m, v in VUS.items() if "panne" in v}
chk(f"le balayage ouvre les {len(MODULES)} modules du registre, tape et calcule sans panne", len(MODULES) >= 20 and not _pannes, _pannes)
_fautes = {m: sorted({f"{lieu} : …{ex}" for lieu, ex in v["indexes"]})[:3] for m, v in VUS.items() if v.get("indexes")}
chk("un texte tapé avec un tiret bas ne porte d'indice nulle part : résultat, données, vues, fenêtres de chaque module", not _fautes, _fautes)
_tapes = {m: len(v.get("tapes", [])) for m, v in VUS.items()}
_muets = [m for m, v in VUS.items() if v.get("tapes") and not v["tel_quel"]]
chk(f"le balayage n'est pas vide : {sum(_tapes.values())} champs tapés dans {sum(1 for n in _tapes.values() if n)} modules, et chacun redit ce "
    "qu'on y a tapé, tel quel", sum(1 for n in _tapes.values() if n) >= 18 and sum(_tapes.values()) >= 50 and not _muets, (_tapes, _muets))
# les lieux où le défaut se lisait (27/12/2026) : le balayage y passe bien
chk("il passe par les quatre lieux du défaut : la « Note entière » du taux (deux poutres), l'objectif de la maturité, le sondage du sol, "
    "le cas d'une fondation de grue",
    "nom" in VUS["taux"].get("tapes", []) and "objectifs/0/nom" in VUS["age"].get("tapes", []) and "sondages/0/nom" in VUS["sol"].get("tapes", [])
    and "charges/cas/0/nom" in VUS["fondation_grue"].get("tapes", []),
    {m: VUS[m].get("tapes") for m in ("taux", "age", "sol", "fondation_grue")})
_note = appeler(module="taux", action="dupliquer", etat=appeler(module="taux", action="nouveau")["etat"], index=0)
_note = appeler(module="taux", action="modifier", etat=_note["etat"], chemin=["nom"], valeur="POUTRE_B12_NIVEAU_1")
chk("taux d'armature, deux poutres : la « Note entière » écrit « POUTRE_B12_NIVEAU_1 » tel quel, et « Vc », « ρc » gardent leur indice",
    "Note entière" in _note["resultat"] and "<b>POUTRE_B12_NIVEAU_1</b>" in _note["resultat"] and "V<sub>c</sub>" in _note["resultat"]
    and "<sub>B12" not in _note["resultat"], re.findall(r"<b>POUTRE[^/]{0,60}", _note.get("resultat", ""))[:2])

# ================================================================ 2. les briques
chk("symb_math : un nom cité se lit tel quel, les symboles à côté de lui gardent leur indice ; sans nom, ou sans tiret bas, rien ne change",
    C.symb_math("POUTRE_B12 : N_Ed ≤ N_Rd", ("POUTRE_B12",)) == "POUTRE_B12 : N<sub>Ed</sub> ≤ N<sub>Rd</sub>"
    and C.symb_math("N_Ed ≤ N_Rd", ("POUTRE_B12", None, "")) == C.symb_math("N_Ed ≤ N_Rd") == "N<sub>Ed</sub> ≤ N<sub>Rd</sub>"
    and C.symb_math("P1 : N_Ed", ("P1",)) == "P1 : N<sub>Ed</sub>"
    and C.symb_math("A_1 puis A_1_B2", ("A_1_B2", "A_1")) == "A_1 puis A_1_B2"                       # (le plus long d'abord)
    and C.symb_math("<P_1> & N_Ed", ("<P_1>",)) == "&lt;P_1&gt; &amp; N<sub>Ed</sub>",             # (un nom tapé reste échappé)
    [C.symb_math("POUTRE_B12 : N_Ed ≤ N_Rd", ("POUTRE_B12",)), C.symb_math("A_1 puis A_1_B2", ("A_1_B2", "A_1")), C.symb_math("<P_1> & N_Ed", ("<P_1>",))])
_l = C.ligne_verif("POUTRE_B12", "92,7 kg", None, "c", etat_txt="85,8 kg/m³", noms=("POUTRE_B12",))
chk("ligne_verif : le nom tapé d'une ligne tel quel ; un nom du moteur garde ses indices ; sans « noms », la sortie d'avant à l'octet près",
    "<b>POUTRE_B12</b>" in _l and "<b>N<sub>Ed</sub></b>" in C.ligne_verif("N_Ed", "x", None, "c")
    and C.ligne_verif("Flambement y", "x", 0.5, "p", calcul="s0") == C.ligne_verif("Flambement y", "x", 0.5, "p", calcul="s0", noms=())
    and C.ligne_verif("POUTRE_B12", "x", None, "c").count("<sub>B12</sub>") == 1, _l)
_e = E.entete("Courbe", "C30/37", ["fin du bétonnage à 12 h · L_cr = 3 m", "DECOFFRAGE_N1 21 MPa : J + 10,8"], None, noms=["DECOFFRAGE_N1"])
chk("l'en-tête d'une vue : le nom d'un objectif tel quel dans sa ligne, « L_cr » avec son indice dans l'autre",
    '<div class="l3">DECOFFRAGE_N1 21 MPa : J + 10,8</div>' in _e and "L<sub>cr</sub>" in _e, _e)

# ================================================================ 3. le refus
_date = appeler(module="age", action="modifier", etat=appeler(module="age", action="nouveau")["etat"], chemin=["date"], valeur="LUNDI_12")
chk("un refus cite la saisie telle qu'elle a été tapée : « Date illisible « LUNDI_12 » », et le bandeau l'écrit sans indice",
    "« LUNDI_12 »" in (_date.get("message") or "") and "« LUNDI_12 »" in C.refus_html(_date["message"]) and "<sub>" not in C.refus_html(_date["message"]),
    _date.get("message"))
chk("le refus : hors de la citation, un symbole est nommé puis indexé (« tw » : t et son indice w) ; dans la citation, « tw » reste « tw »",
    C.refus("« tw » n'est pas un nombre : tw attendu en mm") == "« tw » n'est pas un nombre : t_w attendu en mm"
    and C.refus_html("« N_Ed » : N_Ed est une compression, donc positive <b>") == "« N_Ed » : N<sub>Ed</sub> est une compression, donc positive &lt;b&gt;"
    and C.refus("") == "" and C.refus_html("deux « a_1 » et « b_2 » : c_3") == "deux « a_1 » et « b_2 » : c<sub>3</sub>",
    [C.refus("« tw » n'est pas un nombre : tw attendu en mm"), C.refus_html("deux « a_1 » et « b_2 » : c_3")])

# ================================================================ 4. les mutations
_vraie = C.symb_math
C.symb_math = lambda s, noms=(): _vraie(s)                    # sans « noms » : l'état du 27/12 au matin
try:
    _mut = {m: balayer(m) for m in ("taux", "age", "sol", "fondation_grue")}
    _ligne_mut = C.ligne_verif("POUTRE_B12", "x", None, "c", noms=("POUTRE_B12",))
finally:
    C.symb_math = _vraie
chk("mutation · sans « noms » : le balayage retrouve le nom indexé dans les quatre modules, et la ligne d'un résultat aussi — la suite rougit",
    all(v.get("indexes") for v in _mut.values()) and "<sub>B12</sub>" in _ligne_mut, {m: len(v.get("indexes", [])) for m, v in _mut.items()})
_vrai_refus = C.refus
C.refus = C.indices                                           # sans la règle des citations : l'état du 27/12 au matin
try:
    _m = appeler(module="corniere", action="modifier", etat=appeler(module="corniere", action="nouveau")["etat"], chemin=["a"], valeur="tw")
finally:
    C.refus = _vrai_refus
_b = appeler(module="corniere", action="modifier", etat=appeler(module="corniere", action="nouveau")["etat"], chemin=["a"], valeur="tw")
chk("mutation · le routeur sans la règle des citations : la saisie « tw » revient « t_w » dans son refus — la suite rougit",
    "« tw »" in (_b.get("message") or "") and "« t_w »" in (_m.get("message") or ""), [_b.get("message"), _m.get("message")])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
