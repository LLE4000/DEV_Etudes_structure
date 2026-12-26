# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « la notation du rapport de flèche » (lot DH, classe 6 ; plan G2, K6.0, K6.1, K6.2).

Le site écrivait le même rapport de trois façons (« L/383, L = 2 × 2,00 m » au choix de profilé, « 2L/315 » à la
bibliothèque, « L/100 » pour un montant de garde-corps où L vaut H) et la bibliothèque rapportait une poutre continue à
sa plus grande travée sans le dire — 8 + 2 m écrite « L/1 364 » au lieu de L/763 : NON CONSERVATIF. La règle (décisions
du propriétaire des 14/12 et 15/12/2026, Q4 a du 16/12/2026) : « L/n », suivi de « , L = base » quand L n'est pas la
portée unique de l'élément ; n est le PLUS PETIT L_zone/max|f_zone| (une travée à sa portée, une console et un débord à
2 × leur longueur) ; un montant de garde-corps écrit sa limite « H/100 », une lisse « L/100 ».

TROIS ÉTAGES :
1. LA PROPRIÉTÉ, par le routeur (comme l'écran) : le n affiché égale le minimum des L_zone/max|f_zone| d'une référence
   INDÉPENDANTE — l'oracle rationnel figé (tests/donnees/barre_extremes_exacts.json) ET une lecture dense à 20 001
   points par zone du champ de rdm.poutres (la bibliothèque) ; la plaque A-L-A-L contre une lecture dense de son champ
   (141 × 141 points ; la convention L = min(a ; b) est gardée, K6.1) ; le montant de garde-corps : la limite vaut
   H/100. Cas : console, débord, continues 6 + 4 m et 8 + 2 m, plaque A-L-A-L, montant, barres du choix de profilé.
2. L'ÉCRITURE rendue : aucun facteur devant L (« 2L/… ») ; chaque rapport d'un élément qui n'a pas une portée unique dit
   sa base ; un très grand rapport s'écrit « L/> 100 000 » ; tout rapport « L/chiffres » d'une zone de résultat (après
   « · » ou « ( ») vient du FORMATEUR (``FORMATEURS`` : espionné pendant le rendu) — une formule (« q1·L/2 »,
   « MB·L/6 ») ou une condition (« t > L/10 », « ≤ L/300 ») n'est pas un rapport et ne rougit pas.
3. LE CODE (arbre syntaxique des fichiers expédiés) : aucun « L/{…} », « H/{…} », « 2L », « {…ratio}/{…} », « L/x »
   symbolique, « "L/%d" % n », « "L/{}".format(n) » (ces deux-là : constat de relecture du 16/12/2026) hors du
   formateur ; la convention « console et débord = 2 × leur longueur » a UNE source,
   rdm.poutres.FACTEUR_BOUT_LIBRE, IMPORTÉE par le moteur et la bibliothèque (K6.0) : aucun littéral « 2.0 if … console ».

Les fautes de 38a8e33 sont au registre (tests/donnees/registres/notation_fleche.json), qui ne peut que rétrécir.

    /usr/bin/python3.12 tests/test_notation_fleche.py            (une vingtaine de secondes)
"""
import ast
import collections
import copy
import html
import importlib
import importlib.util
import json
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from outils_gardes import registre as RG  # noqa: E402

NOM = "notation_fleche"
EXACTS = os.path.join(RACINE, "tests", "donnees", "barre_extremes_exacts.json")
OK, KO = [], []
# le FORMATEUR du rapport, sa source unique depuis K6.1 : api_web/fleche.py (un fichier versionné : « L/… » est un résultat
# affiché, il compte dans l'empreinte de chaque module qui l'écrit) — (module, fonction) espionnés pendant le rendu
FORMATEURS = (("api_web.fleche", "rapport_fleche"), ("api_web.fleche", "base_fleche"), ("api_web.fleche", "rapport"),
              ("api_web.fleche", "limite"))
# (les fichiers et fonctions du formateur : l'arbre syntaxique les laisse écrire « L/{…} »)
FORMATEURS_CODE = {("api_web/fleche.py", f) for f in ("longueur_base", "rapport", "base_fleche", "_avec_base", "rapport_fleche", "limite")}
# les écritures JUSTIFIÉES (une limite de norme ou une formule écrites par le MOTEUR, pas un rapport rendu), avec leur raison :
# le moteur ne passe pas par api_web (il CALCULE et NOMME ; l'écran et la note écrivent)
_LIMITE_BOIS = ("limite de norme, EN 1995-1-1 tableau 7.2, écrite par le MOTEUR du bois (l'aide d'un champ, le refus d'une "
                "valeur hors de la liste) : le moteur n'importe pas api_web ; l'écran et la note écrivent leurs limites par "
                "api_web/fleche.limite")
JUSTIFIES = {
    ("acier/garde_corps/membres.py", "methode_defaut", "« L/x » symbolique"):
        "la CLÉ du mode de flèche (« L/x » ou « mm ») dans l'état de la note : une valeur de choix, pas un texte affiché ; "
        "acier/garde_corps/membres.py n'est pas modifié (il compte dans 23 empreintes)",
    ("bois/poutre/moteur.py", "_aides", "« L/{…} »"): _LIMITE_BOIS,
    ("bois/poutre/entree.py", "normaliser", "« L/{…} »"): _LIMITE_BOIS,
    # (lot DH, étape 4, P9 — K6.2, décision du bureau du 19/12/2026, D8 a) le garde-corps : la limite du montant s'écrit
    # « H/x », celle d'une console « e/x », celle d'une lisse « L/x » — l'écran et la note par api_web/fleche.limite (la
    # lettre, x tel que saisi) ; restent, JUSTIFIÉS :
    ("acier/garde_corps/formules.py", "<module>", "« L/x » symbolique"):
        "les GABARITS des formules du moteur (« H/x », « L/x », le gabarit d'une formule que le moteur évalue et dont la note "
        "imprime les valeurs) : le moteur n'importe pas api_web",
    ("acier/garde_corps/methode.py", "<module>", "« L/{…} »"):
        "le texte de méthode du DÉFAUT (x = FLECHE_X_DEFAUT), écrit par le moteur ; la note y écrit la limite SAISIE par "
        "api_web/fleche.limite (methode.sections(…, fleche=…))",
    ("acier/garde_corps/etat.py", "controle_saisie", "« L/{…} »"):
        "le REFUS de la saisie x (« x doit dépasser 1 »), écrit par le moteur, qui n'importe pas api_web : il nomme la saisie",
    ("acier/garde_corps/note.py", "Calcul.fleche_adm", "« L/x » symbolique"):
        "la CLÉ du mode de flèche (« L/x » ou « mm », membres.methode_defaut) comparée : une valeur de choix, pas un texte",
    ("api_web/garde_corps.py", "_fleche_txt", "« L/x » symbolique"):
        "la CLÉ du mode de flèche (« L/x » ou « mm ») comparée : une valeur de choix, pas un texte",
    ("api_web/garde_corps.py", "formulaire", "« L/x » symbolique"):
        "la CLÉ du segment du mode de flèche (« L/x », sa valeur dans l'état ; le libellé dit « longueur / x »)",
    ("bois/poutre/moteur.py", "<module>", "« L/x » symbolique"):
        "formule symbolique « w_inst = w_g + w_q ≤ L / n » (l'énoncé d'une vérification du moteur, EN 1995-1-1 § 7.2) : n "
        "n'y est pas un nombre, aucun rapport n'est écrit",
}
TRES_GRAND = 100000


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:4000].replace("\n", "\n        | ")))


# ====================================================================== lire ce que l'écran écrit
_BALISES = re.compile(r"<(style|script|title)\b[^>]*>.*?</\1\s*>", re.S | re.I)


def texte(h: str) -> str:
    """Le texte visible d'un fragment : balises ôtées (une balise sépare deux mots), entités lues, blancs réduits ; les
    espaces insécables deviennent des espaces (« 1 364 » reste un nombre)."""
    t = re.sub(r"<[^>]+>", " ", _BALISES.sub(" ", h or ""))
    t = html.unescape(t).replace(" ", " ").replace(" ", " ")
    return re.sub(r"\s+", " ", t)


def fragments(rep, exclus=("etat", "carnet", "donnees", "fichier")) -> str:
    """Le texte visible de tous les fragments d'une réponse, hors des champs (Données) et de l'état."""
    out = []

    def v(x, k=None):
        if isinstance(x, dict):
            for kk, y in x.items():
                if kk not in exclus:
                    v(y, kk)
        elif isinstance(x, list):
            for y in x:
                v(y, k)
        elif isinstance(x, str):
            out.append(texte(x))
    v(rep)
    return " ⏐ ".join(out)


_NOMBRE = r"\d{1,3}(?: \d{3})+|\d+"
RAPPORT = re.compile(r"(?<![\w·./])(\d?)\s?([LH])\s?/\s?(>\s?)?(" + _NOMBRE + r")(?!\d|,\d)")


def rapports(t: str) -> list:
    """Chaque « L/n » (ou « kL/n », « H/n ») du texte : (facteur, lettre, n, avant, après, sorte) ; « sorte » : « rapport »
    (après « · » ou « ( » : un rapport obtenu), « limite » (après ≤, ≥, <, >, =, « à », ou un mot : une limite, une
    condition), « formule » (collé à « · » : « q1·L/2 »)."""
    out = []
    for m in RAPPORT.finditer(t):
        avant, apres = t[max(0, m.start() - 24):m.start()], t[m.end():m.end() + 40]
        a = avant.rstrip()
        if avant.endswith("·"):
            sorte = "formule"
        elif a.endswith(("·", "(")):
            sorte = "rapport"
        else:
            sorte = "limite"
        n = int(m.group(4).replace(" ", ""))
        out.append({"facteur": m.group(1), "lettre": m.group(2), "plus_grand": bool(m.group(3)), "n": n, "avant": avant,
                    "apres": apres, "sorte": sorte, "ecrit": m.group(0)})
    return out


class Espion:
    """Les textes que le FORMATEUR a rendus pendant une requête (chacune de ses fonctions, là où elle existe)."""

    def __init__(self):
        self.vus, self._orig = [], []

    def __enter__(self):
        for mod, fon in FORMATEURS:
            try:
                m = importlib.import_module(mod)
            except ImportError:
                continue
            f = getattr(m, fon, None)
            if f is None:
                continue

            def espion(*a, _f=f, **k):
                s = _f(*a, **k)
                self.vus.append(texte(s or ""))
                return s
            setattr(m, fon, espion)
            self._orig.append((m, fon, f))
        return self

    def __exit__(self, *a):
        for m, fon, f in self._orig:
            setattr(m, fon, f)


def _req(q):
    from api_web import routeur as R
    return json.loads(R.traiter(json.dumps(q)))


# ====================================================================== 1 + 2. les cas rendus
def _lecture_dense_poutres(prm) -> float:
    """Le plus petit L_i/max|f_i| de la poutre de la bibliothèque, par une lecture DENSE (20 001 points par travée) du
    champ de rdm.poutres — indépendante de sa recherche d'extrêmes. Une console : 2 × sa longueur."""
    from api_web import biblio_poutres as BP
    from rdm import poutres as PO
    _, o = BP.lire(dict(prm))
    sol = PO.resoudre(o["modele"], o["Ls"], o["charges"], o["EI"])
    best = None
    for t in sol.travees:
        x0, L = t.x0, t.L
        fmax = max(abs(sol.evaluer(x0 + L * k / 20000)["f"]) for k in range(20001))
        L_ref = (2.0 if o["modele"] == "console" else 1.0) * L       # (la convention, écrite ICI : une référence indépendante)
        if fmax > 0:
            r = L_ref / fmax
            best = r if best is None else min(best, r)
    return best


def _lecture_dense_plaque(prm):
    """(L = min(a ; b), le plus grand |w| lu en 141 × 141 points du champ de rdm.plaques) — la convention de la
    bibliothèque (K6.1 la garde) ; la lecture est indépendante de sa recherche du maximum (grille 20 × 20 + section d'or)."""
    from api_web import biblio_plaques as BL
    from rdm import plaques as PQ
    _, o = BL.lire(dict(prm))
    res = PQ.calculer(o["a"], o["b"], o["bords"], o["q"], o["E"], o["nu"], o["t"])
    S = res["solution"]
    n = 140
    w = max(abs(S.champ(o["a"] * i / n, o["b"] * j / n)["w"]) for i in range(n + 1) for j in range(n + 1))
    return res["L"], w


def _rendre_profil(barre):
    from api_web import profil as P
    etat = P.etat_de([copy.deepcopy(barre)])
    with Espion() as esp:
        rep = _req({"module": "profil", "action": "calculer", "etat": etat})
    return rep, esp.vus


def cas_rendus() -> list:
    """[(nom du cas, texte des zones de résultat, textes du formateur, attendu)] — attendu : {"n": rapport exact,
    "base": True si une base doit suivre, "tolerance": demi-unité (+ la lecture)}."""
    with open(EXACTS, encoding="utf-8") as f:
        ex = json.load(f)["cas"]
    out = []
    for cle, nom in (("console2", "bibliothèque · console de 2 m"), ("continue64", "bibliothèque · continue 6 + 4 m"),
                     ("continue82", "bibliothèque · continue 8 + 2 m, q sur la travée 2")):
        c = ex[f"bibliotheque/{cle}"]
        with Espion() as esp:
            rep = _req({"action": "consulter", "bibliotheque": "autres", "rubrique": "poutres", "params": c["params"]})
        t = fragments({k: rep.get(k) for k in ("tableau", "bande")})
        n_ex = float(c["service"][0]["rapport"])
        out.append((nom, t, esp.vus, {"n": n_ex, "dense": _lecture_dense_poutres(c["params"]), "base": True}))
    prm = dict(ex["bibliotheque/console2"]["params"], I=200)          # (E·I = 420 kN·m² : f > L/100, l'avertissement)
    with Espion() as esp:
        rep = _req({"action": "consulter", "bibliotheque": "autres", "rubrique": "poutres", "params": prm})
    out.append(("bibliothèque · console très souple (E·I = 420 kN·m²)", fragments({k: rep.get(k) for k in ("tableau", "bande")}),
                esp.vus, {"base": True}))
    prm = {"a": 4, "b": 1, "t": 200, "bx0": "A", "bxa": "A", "by0": "L", "byb": "L", "g": "w"}
    with Espion() as esp:
        rep = _req({"action": "consulter", "bibliotheque": "autres", "rubrique": "plaques", "params": prm})
    L, w = _lecture_dense_plaque(prm)
    out.append(("bibliothèque · plaque 4 × 1 m A-L-A-L", fragments({"bande": rep.get("bande")}), esp.vus,
                {"n": L / w, "dense": L / w, "base": True, "plaque": True}))
    prm = {"a": 4, "b": 1, "t": 200, "bx0": "L", "bxa": "L", "by0": "A", "byb": "A", "g": "w"}
    with Espion() as esp:
        rep = _req({"action": "consulter", "bibliotheque": "autres", "rubrique": "plaques", "params": prm})
    out.append(("bibliothèque · plaque 4 × 1 m L-A-L-A (très grand rapport)", fragments({"bande": rep.get("bande")}), esp.vus,
                {"tres_grand": True, "base": True}))
    for cle, nom in (("fige/K1", "choix de profilé · console de 3 m"), ("fige/D1", "choix de profilé · 6 m + débord de 2 m"),
                     ("fige/CIP", "choix de profilé · continue 6 + 3 m, Q = 120 kN à 7,50 m"),
                     ("construit/CONT282", "choix de profilé · continue 2 + 8 + 2 m"),
                     ("construit/BIENC8", "choix de profilé · bi-encastrée 8 m, P à 4,21 m")):
        c = ex[cle]
        # (second audit, 24/12/2026 : l'oracle combine des cas entiers — ses charges d'exploitation d'un bloc ; le harnais suit)
        rep, vus = _rendre_profil(dict(c["barre"], combinaisons=dict(c["barre"].get("combinaisons") or {}, exploitation_bloc=True)))
        t = fragments({k: rep.get(k) for k in ("resultat", "volets", "vues")})
        out.append((nom, t, vus, {"n": float(c["service"][0]["rapport"]), "base": cle != "construit/BIENC8"}))
    from api_web import profil as P
    e = P.nouvel_etat()
    for ch, v in (("travees/0", "1"), ("cas/0/charges/0/v", "0.05"), ("cas/1/charges/0/v", "0.05"), ("poids_propre", False)):
        P.modifier(e, ch.split("/"), v)
    rep, vus = _rendre_profil(e["elements"][0])
    out.append(("choix de profilé · 1 m sous 0,1 kN/m (très grand rapport)",
                fragments({k: rep.get(k) for k in ("resultat", "volets")}), vus, {"tres_grand": True}))
    return out


def fautes_rendues() -> list:
    """[(clé, détail)] des fautes de notation et de la propriété, cas par cas."""
    out = []
    for nom, t, vus, att in cas_rendus():
        rs = rapports(t)
        produits = {r["ecrit"].replace(" ", "") for s in vus for r in rapports(s)}
        for r in rs:
            if r["facteur"] and r["sorte"] != "formule":
                out.append((f"{nom} · un facteur devant L (« {r['ecrit']} »)", r["avant"][-20:] + r["ecrit"] + r["apres"][:20]))
        ratios = [r for r in rs if r["sorte"] == "rapport" and r["lettre"] == "L"]
        for r in ratios:
            if r["ecrit"].replace(" ", "") not in produits:
                out.append((f"{nom} · un rapport écrit hors du formateur", r["avant"][-24:] + r["ecrit"] + r["apres"][:24]))
            if att.get("base") and not re.match(r"\s?, ?L ?=", r["apres"]):
                out.append((f"{nom} · un rapport sans sa base (« , L = … »)", r["ecrit"] + r["apres"][:30]))
            if r["n"] >= TRES_GRAND and not r["plus_grand"]:
                out.append((f"{nom} · un très grand rapport écrit en chiffres (la règle : « L/> 100 000 »)", r["ecrit"]))
        if "n" in att:
            ns = sorted({r["n"] for r in ratios})
            if not ns:
                out.append((f"{nom} · aucun rapport L/n écrit", t[:200]))
            else:
                tol = 0.5 + 1e-9 * att["n"]
                faux = [n for n in ns if abs(n - att["n"]) > tol]
                if faux:
                    out.append((f"{nom} · le rapport écrit n'est pas le plus petit L_zone/max|f_zone|",
                                f"écrit L/{faux} ; exact L/{att['n']:.4f}"))
            if "dense" in att and att["dense"] is not None and abs(att["dense"] - att["n"]) > 1e-6 * att["n"] + (1.0 if att.get("plaque") else 0):
                out.append((f"{nom} · les deux références ne s'accordent pas (oracle et lecture dense)",
                            f"oracle {att['n']}, lecture dense {att['dense']}"))
    return out + fautes_garde_corps()


def fautes_garde_corps(rep=None) -> list:
    """Le montant d'un garde-corps (une console de hauteur H) : sa limite s'écrit avec SA lettre, « H/x » ou « H/100 »
    (décision Q4 a du 16/12/2026 ; lot DH, étape 4, P9 — K6.2 : la lettre ou le nombre sont lus, ``([LH]) ?/ ?(x|n)``) et
    VAUT H/x — H et x ceux de l'ÉTAT (avant, H était lu dans un « elements » que l'état n'a pas : la comparaison ne jouait
    jamais) ; la lisse garde « L/x »."""
    out = []
    rep = rep if rep is not None else _req({"module": "garde_corps", "action": "nouveau"})
    t = fragments({k: rep.get(k) for k in ("resultat", "volets")})
    etat = rep.get("etat") if isinstance(rep.get("etat"), dict) else {}
    cas = (etat.get("cas") or [{}])[etat.get("actif", 0) or 0]
    H_ = (cas.get("geometrie") or {}).get("H")
    H = float(H_) if H_ not in (None, "") else 1100.0          # (champ vide : la hauteur par défaut du moteur)
    x = float((cas.get("methode") or {}).get("fleche_val") or 100.0)

    def nombre(s):
        return float(s.replace(" ", "").replace("\u202f", "").replace(",", "."))
    vus = 0
    for m in re.finditer(r"f ?adm = ([LH]) ?/ ?(x|\d[\d ,]*) = (\d[\d \u202f]*)/(\d[\d ,]*) = ([\d \u202f,]+) mm", t):
        avant = t[max(0, m.start() - 160):m.start()]
        montant = "H³" in re.split(r"f ?adm", avant)[-1] or "H 3" in re.split(r"f ?adm", avant)[-1]
        if not montant:
            continue
        vus += 1
        lettre, a, xx, val = m.group(1), nombre(m.group(3)), nombre(m.group(4)), nombre(m.group(5))
        if lettre != "H":
            out.append(("garde-corps · montant : la limite s'écrit avec L (« L/x ») — décision Q4 a : « H/100 »", m.group(0)))
        if abs(val - a / xx) > 0.05 or abs(a - H) > 1e-6 or abs(xx - x) > 1e-6:
            out.append(("garde-corps · montant : la limite n'est pas H/x", f"{m.group(0)} ; H = {H:g}, x = {x:g}"))
    if not vus:
        out.append(("garde-corps · le montant n'est pas trouvé dans les fenêtres de calcul", t[:200]))
    # (lot DH, étape 4, P9 — K6.2, 22/12/2026) chaque limite NOMMÉE par ses éléments porte LEUR lettre, partout où l'écran
    # l'écrit (hypothèses, résumé, cartouche) : « H/100 (montants) », « e/100 (consoles) », « L/100 (lisses, barreaux) » —
    # sur le garde-corps par défaut ET au mur (une console : l'écrivain prend une autre branche)
    murale = _req({"module": "garde_corps", "action": "modifier", "etat": rep.get("etat"), "chemin": ["type"], "valeur": "murale"})
    tm = fragments({k: murale.get(k) for k in ("resultat", "volets")})
    nommees = 0
    for texte in (t, tm):
        for m in re.finditer(r"(?<![\w/])(\w{1,2}) ?/ ?[\d \u202f,]+ \((montants|consoles|lisses, barreaux)\)", texte):
            nommees += 1
            if m.group(1) != LETTRE_DES[m.group(2)]:
                out.append((f"garde-corps · la limite des {m.group(2)} s'écrit avec {m.group(1)} — « {LETTRE_DES[m.group(2)]}/x » "
                            "(K6.2)", m.group(0)))
    if not re.search(r"\((consoles)\)", tm) or not nommees:
        out.append(("garde-corps · les limites nommées par leurs éléments ne sont pas trouvées (défaut et au mur)", tm[:200]))
    return out


def fautes_feuille() -> list:
    """(Lot DH, étape 5 ; reliquat 6) la FEUILLE DE CALCUL de la bibliothèque écrit le calcul du rapport que la bande publie — « L₂/|f₂| =
    2 000 / 2,62 = L/763 » — et la division refaite à la main, sur les nombres ÉCRITS, retombe sur lui ; avant, elle n'écrivait que la
    flèche de la travée qui gouverne. Une console : « 2·L/|f_max| = 2 × 2 000 / … »."""
    with open(EXACTS, encoding="utf-8") as f:
        ex = json.load(f)["cas"]
    out = []

    def nombre(t):
        return float(t.replace("\u202f", "").replace(" ", "").replace(",", "."))
    for cle, travee in (("console2", ""), ("continue64", "2"), ("continue82", "2")):
        c = ex[f"bibliotheque/{cle}"]
        rep = _req({"action": "consulter", "bibliotheque": "autres", "rubrique": "poutres", "params": c["params"]})
        ligne = re.search(r'<tr data-terme="rapport".*?</tr>', rep["tableau"], re.S)
        t = fragments({"l": ligne.group(0)}) if ligne else ""
        m = re.search(r"= (?:(\d+) × )?([\d \u202f]+) / ([\d,]+) L/([\d \u202f]+)", t)
        n = float(c["service"][0]["rapport"])
        if not m:
            out.append((f"bibliothèque · {cle} · la feuille n'écrit pas le calcul du rapport", t[:200]))
            continue
        refait = float(m.group(1) or 1) * nombre(m.group(2)) / nombre(m.group(3))
        if round(refait) != nombre(m.group(4)) or abs(nombre(m.group(4)) - n) > 0.5001 or (travee and f"L {travee}" not in t):
            out.append((f"bibliothèque · {cle} · le calcul écrit du rapport ne donne pas le rapport publié", f"{t[:160]} ; refait {refait:.2f}, exact {n:.2f}"))
    return out


# K6.2 (décision du bureau du 19/12/2026) : la lettre de la longueur de chaque élément
LETTRE_DES = {"montants": "H", "consoles": "e", "lisses, barreaux": "L"}


def fautes_laterale(rep=None) -> list:
    """(Lot DH, étape 4, Traitement — constat de relecture « écritures » 1 ; E5 du 19/12/2026) UNE LETTRE, UNE
    VALEUR dans une même réponse : en fixation latérale, le montant est une console de H + d_h (il descend de d_h le long du
    nez de dalle) — sa limite s'écrit « (H + d_h)/x = (1100 + 50)/100 », chaque lettre avec la valeur qu'elle a dans l'état
    (H = 1 100, d_h = 50) ; « H/x = 1150/100 » (H valant ailleurs 1 100 sur le même écran) est une faute, comme toute
    lettre H écrite avec une autre valeur que celle de l'état (« M₁ = P₁·H = 0,45 × 1150/10³ »)."""
    out = []
    if rep is None:
        r0 = _req({"module": "garde_corps", "action": "nouveau"})
        etat = r0.get("etat")
        for ch, val in ((["methode", "mode"], "eurocode"), (["fixation", "type"], "laterale")):
            r0 = _req({"module": "garde_corps", "action": "modifier", "etat": etat, "chemin": ch, "valeur": val})
            etat = r0.get("etat", etat)
        rep = r0
    t = fragments({k: rep.get(k) for k in ("resultat", "volets")}).replace("d h ", "d_h ").replace("d h)", "d_h)")
    etat = rep.get("etat") if isinstance(rep.get("etat"), dict) else {}
    cas = (etat.get("cas") or [{}])[etat.get("actif", 0) or 0]
    H = float((cas.get("geometrie") or {}).get("H") or 1100.0)
    dh = float(((cas.get("fixation") or {}).get("platine") or {}).get("d_h") or 0.0)
    x = float((cas.get("methode") or {}).get("fleche_val") or 100.0)

    def nombre(s):
        return float(s.replace(" ", "").replace("\u202f", "").replace(",", "."))
    vus = 0
    for m in re.finditer(r"f ?adm = \(H \+ d_h ?\) ?/ ?x = \((\d[\d \u202f,]*) \+ (\d[\d \u202f,]*)\)/(\d[\d ,]*) = ([\d \u202f,]+) mm", t):
        vus += 1
        a, b, xx, val = (nombre(m.group(k)) for k in range(1, 5))
        if abs(a - H) > 1e-6 or abs(b - dh) > 1e-6 or abs(xx - x) > 1e-6 or abs(val - (a + b) / xx) > 0.05:
            out.append(("garde-corps latéral · la limite du montant n'est pas (H + d_h)/x de l'état", f"{m.group(0)} ; H = {H:g}, d_h = {dh:g}"))
    # chaque lettre H écrite avec sa valeur (« H = 1150 », « H/x = 1150/100 », « P₁·H = 0,45 × 1150 ») vaut celle de l'état
    for m in re.finditer(r"(?<![\w(])H ?/ ?x = (\d[\d \u202f,]*)/|(?<![\w(])H = (\d[\d \u202f,]*) ?mm|·H = [\d,]+ × (\d[\d \u202f,]*)", t):
        v = nombre(next(g for g in m.groups() if g))
        if abs(v - H) > 1e-6:
            out.append(("garde-corps latéral · la lettre H porte une autre valeur que la hauteur H de l'état", f"{m.group(0)} ; H = {H:g}"))
    if dh <= 0 or not vus:
        out.append(("garde-corps latéral · la limite « (H + d_h)/x » du montant n'est pas trouvée", f"d_h = {dh:g} ; {t[:160]}"))
    return out


def liaison_garde_corps() -> None:
    """K6.2 — LE TEST DE LIAISON : le montant par défaut (H = 1 100 mm, x = 100) écrit sa limite « H/x = 1 100/100 = 11 mm »
    (étape 5 : les milliers séparés dans une ligne de calcul aussi), et le contrôle du montant (``fautes_garde_corps``) rougit si le moteur rapporte la limite à une autre longueur — la
    MUTATION « L = 2 × H » (la limite d'un montant calculée sur 2 × H : 22 mm) est vue."""
    rep = _req({"module": "garde_corps", "action": "nouveau"})
    t = fragments({k: rep.get(k) for k in ("resultat", "volets")})
    chk("K6.2 · liaison : le montant par défaut écrit « H/x = 1 100/100 = 11 mm » (H = 1 100, x = 100), et le contrôle du "
        "montant n'y voit rien", bool(re.search(r"f ?adm = H ?/ ?x = 1[ \u202f]100/100 = 11 mm", t)) and not fautes_garde_corps(rep),
        re.findall(r"f ?adm = [^⏐]{0,40}", t)[:4])
    from acier.garde_corps import formules as GFO
    vrai = GFO._limites

    def deux_h(v, meth, fy, longueur="portee", hauteur=None):
        if longueur == "montant":                   # la MUTATION : la limite du montant rapportée à 2 × H
            v = dict(v, L=2 * v["L"], fleche_lim=2 * v["fleche_lim"])
        return vrai(v, meth, fy, longueur, hauteur)
    GFO._limites = deux_h
    try:
        vu = fautes_garde_corps(_req({"module": "garde_corps", "action": "nouveau"}))
    finally:
        GFO._limites = vrai
    chk("K6.2 · mutation « L = 2 × H » (la limite du montant sur 2 × H, 22 mm) → le contrôle du montant rougit",
        any("n'est pas H/x" in k for k, _ in vu), vu)
    from api_web import fleche as AFL
    vraie = AFL.limite
    AFL.limite = lambda n, fl=None, travees=(), lettre="L": vraie(n, fl, travees)     # la MUTATION : « L » pour tous
    try:
        vu = fautes_garde_corps(_req({"module": "garde_corps", "action": "nouveau"}))
    finally:
        AFL.limite = vraie
    chk("K6.2 · mutation « L/100 pour tous » (l'écrivain sans la lettre de la longueur) → « L/100 (montants) » et « L/100 "
        "(consoles) » sont vus", {k.split(" s'écrit")[0] for k, _ in vu} >= {"garde-corps · la limite des montants",
                                                                             "garde-corps · la limite des consoles"}, vu)
    # (Traitement de l'étape 4, constat « écritures » 1) la console d'un montant en fixation latérale : (H + d_h), chaque
    # lettre avec SA valeur ; la MUTATION « H pour la console » (l'écriture d'avant : « H/x = 1150/100 ») est vue
    from api_web import biblio_poutres as BP  # noqa: PLC0415
    vu = fautes_feuille()
    chk("la feuille de la bibliothèque écrit le CALCUL du rapport qu'elle publie (console de 2 m, continues 6 + 4 et 8 + 2 m), et la division refaite "
        "sur les nombres écrits retombe sur lui", not vu, vu)
    garde, BP._groupe_rapport = BP._groupe_rapport, lambda sol, fz: ("Rapport de flèche", "", [])
    vu = fautes_feuille()
    BP._groupe_rapport = garde
    chk("… mutation « la feuille d'avant », sans le calcul du rapport → vue (trois cas)", len(vu) == 3, vu)
    vu = fautes_laterale()
    chk("K6.2 · une lettre, une valeur : en fixation latérale, la limite du montant s'écrit « (H + d_h)/x = (1 100 + 50)/100 », "
        "et la lettre H ne porte nulle part une autre valeur que la hauteur H de l'état", not vu, vu[:4])
    vraie_h = GFO.hauteur_console
    GFO.hauteur_console = lambda res, v: ("H", {"H": GFO._s("H", v["H"])})       # la MUTATION : H vaut la console
    try:
        vu = fautes_laterale()
    finally:
        GFO.hauteur_console = vraie_h
    chk("K6.2 · mutation « H = H + d_h » (la console du montant écrite H, 1 150 à côté de H = 1 100) → vue",
        any("autre valeur" in k or "pas trouvée" in k for k, _ in vu), vu[:3])


# ====================================================================== 3. le code
def _fichiers():
    spec = importlib.util.spec_from_file_location("formats_lus_liste", os.path.join(RACINE, "tests", "test_formats_lus.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.fichiers_expedies()


_AVANT_VALEUR = re.compile(r"(?<![\w·.$])(\d?\s?[LH]|\$L\$|\$H\$)\s?[/⁄]\s?$")
# la limite SYMBOLIQUE d'une flèche : « L/x » (garde-corps), « ≤ L / n » (une limite de flèche écrite en formule) — et non
# « s = 100 (L/n) » ni « H/n » de la cornière (un entraxe d'ancrages, une charge par ancrage)
_SYMBOLIQUE = re.compile(r"(?<![\w·.])([LH])\s?/\s?x(?![\w])|≤\s?([LH])\s?/\s?n(?![\w])")
_FACTEUR = re.compile(r"(?<![\w·.])\d\s?L\s?/\s?\d|^\s*\dL\s*$")
# un rapport écrit par l'ancien formatage de Python : « "L/%d" % n », « "L/{}".format(n) »
_GABARIT_POURCENT = re.compile(r"(?<![\w·.$])\d?\s?[LH]\s?[/⁄]\s?%")
_GABARIT_FORMAT = re.compile(r"(?<![\w·.$])\d?\s?[LH]\s?[/⁄]\s?\{")


def ecrivains(rel: str, src: str = None) -> list:
    """Chaque écriture d'un rapport ou d'une limite de flèche hors du formateur : (fonction, motif, ligne, source)."""
    if src is None:
        with open(os.path.join(RACINE, rel), encoding="utf-8") as f:
            src = f.read()
    arbre = ast.parse(src)
    out = []
    pile = []

    docs = set()
    for n in ast.walk(arbre):                                 # (une docstring n'est pas affichée)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body \
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            docs.add(id(n.body[0].value))

    def visiter(n):
        nomme = isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        if nomme:
            pile.append(n.name)
        fon = ".".join(pile) or "<module>"
        if (rel, fon.split(".")[-1]) in FORMATEURS_CODE or (rel, fon) in FORMATEURS_CODE:
            if nomme:
                pile.pop()
            return
        if isinstance(n, ast.JoinedStr):
            avant = ""
            for v in n.values:
                if isinstance(v, ast.Constant):
                    avant += str(v.value)
                    continue
                if _AVANT_VALEUR.search(avant):
                    out.append((fon, "« L/{…} »", n.lineno, ast.unparse(n)[:140]))
                src_v = ast.unparse(v.value)
                i = n.values.index(v)
                suite = n.values[i + 1] if i + 1 < len(n.values) else None
                if "ratio" in src_v.lower() and isinstance(suite, ast.Constant) and str(suite.value).startswith("/"):
                    out.append((fon, "« {…ratio}/{…} »", n.lineno, ast.unparse(n)[:140]))
                avant = ""
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            s = n.value
            if _FACTEUR.search(s):
                out.append((fon, "« 2L »", n.lineno, s[:140]))
            if _SYMBOLIQUE.search(s):
                out.append((fon, "« L/x » symbolique", n.lineno, s[:140]))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add) and isinstance(n.left, ast.Constant) \
                and isinstance(n.left.value, str) and _AVANT_VALEUR.search(n.left.value):
            out.append((fon, "« L/ » + …", n.lineno, ast.unparse(n)[:140]))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod) and isinstance(n.left, ast.Constant) \
                and isinstance(n.left.value, str) and _GABARIT_POURCENT.search(n.left.value):
            out.append((fon, "« L/%… » % …", n.lineno, ast.unparse(n)[:140]))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "format" \
                and isinstance(n.func.value, ast.Constant) and isinstance(n.func.value.value, str) \
                and _GABARIT_FORMAT.search(n.func.value.value):
            out.append((fon, "« L/{} ».format(…)", n.lineno, ast.unparse(n)[:140]))
        for c in ast.iter_child_nodes(n):
            if isinstance(n, ast.JoinedStr) and isinstance(c, ast.Constant):
                continue                                     # (les morceaux d'une f-string sont lus avec elle)
            visiter(c)
        if nomme:
            pile.pop()

    visiter(arbre)
    return out


def ecrivains_tous(fichiers=None) -> list:
    out = []
    for rel in fichiers or _fichiers():
        for fon, motif, ln, s in ecrivains(rel):
            if (rel, fon, motif) in JUSTIFIES:
                continue
            out.append({"fichier": rel, "fonction": fon, "motif": motif, "ligne": ln, "source": s})
    return out


def fautes_convention() -> list:
    """K6.0 : la convention « console et débord = 2 × leur longueur » a UNE source, rdm.poutres.FACTEUR_BOUT_LIBRE,
    IMPORTÉE (pas recopiée) par le moteur des barres et par la bibliothèque ; aucun littéral « 2.0 if … console »."""
    out = []

    def arbre(rel):
        with open(os.path.join(RACINE, rel), encoding="utf-8") as f:
            return ast.parse(f.read())

    po = arbre("rdm/poutres.py")
    if not any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FACTEUR_BOUT_LIBRE" for t in n.targets)
               for n in po.body):
        out.append(("convention · rdm/poutres.py ne définit pas FACTEUR_BOUT_LIBRE (sa source unique)", "K6.0"))
    for rel in ("acier/barre/moteur.py", "api_web/biblio_poutres.py"):
        a = arbre(rel)
        if any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FACTEUR_BOUT_LIBRE" for t in n.targets)
               for n in ast.walk(a)):
            out.append((f"convention · {rel} définit sa propre copie de FACTEUR_BOUT_LIBRE", "à importer de rdm.poutres"))
    for rel in _fichiers():
        for n in ast.walk(arbre(rel)):
            if isinstance(n, ast.IfExp) and isinstance(n.body, ast.Constant) and n.body.value in (2, 2.0) \
                    and "console" in ast.unparse(n.test):
                out.append((f"convention · un littéral « 2.0 if … console » ({rel})", ast.unparse(n)[:100]))
    try:
        from rdm import poutres as PO
        from acier.barre import moteur as MO
        if getattr(PO, "FACTEUR_BOUT_LIBRE", None) != getattr(MO, "FACTEUR_BOUT_LIBRE", None):
            out.append(("convention · le moteur et rdm.poutres n'ont pas le même facteur", ""))
    except ImportError as e:
        out.append(("convention · import impossible", str(e)))
    return out


# ====================================================================== les contrôles de la règle
def _regle():
    t = "f max flèche 12,70 mm x = 2,00 m · 2L/315 ⏐ Flèche supérieure à 2L/100 : hors du domaine · R = q1·L/2 · MB·L/6 · " \
        "Plaque épaisse (t > L/10 = 100 mm) · w inst = 6,56 (L/610) ≤ L/300 = 13,33 mm · 10,5 mm · L/383, L = 2 × 2,00 m · L/1 364"
    vus = [(r["facteur"], r["n"], r["sorte"]) for r in rapports(t)]
    att = [("2", 315, "rapport"), ("2", 100, "limite"), ("", 10, "limite"), ("", 610, "rapport"), ("", 300, "limite"),
           ("", 383, "rapport"), ("", 1364, "rapport")]
    chk("la règle de lecture : rapport (après « · » ou « ( »), limite, formule — « q1·L/2 », « MB·L/6 », « t > L/10 » ne sont "
        "pas des rapports", vus == att, vus)
    src = ('def f(n, info, x):\n    a = f"L/{n}"\n    b = f"{info[\'L_ratio\']}/{n}"\n    c = "2L" if x else "L"\n'
           '    d = "f_adm = L/x"\n    e = f"q1·L/2 = {x}"\n    g = f"t > L/10 = {x} mm"\n    h = "L/" + str(n)\n    k = f"$L$/{x}"\n'
           '    m = "s = 100 (L/n)"\n    p = "H / n"\n    q = "w ≤ L / n"\n    r = "L/%d" % n\n    t = "L/{}".format(n)\n'
           '    u = "%d kN" % n\n')
    vus = sorted((m, ln) for _, m, ln, _ in ecrivains("essai.py", src))
    att = sorted([("« L/{…} »", 2), ("« {…ratio}/{…} »", 3), ("« 2L »", 4), ("« L/x » symbolique", 5), ("« L/ » + …", 8),
                  ("« L/{…} »", 9), ("« L/x » symbolique", 12), ("« L/%… » % …", 13), ("« L/{} ».format(…)", 14)])
    chk("la règle du code : « L/{n} », « {ratio}/{n} », « 2L », « L/x », « \"L/\" + … », « $L$/{…} », « \"L/%d\" % n », "
        "« \"L/{}\".format(n) » — et pas « q1·L/2 », « t > L/10 », « \"%d kN\" % n »", vus == att, vus)


# ====================================================================== la suite
def main(argv) -> int:
    t0 = time.time()
    _regle()
    liaison_garde_corps()
    trouve, details = collections.Counter(), {}
    for k, d in fautes_rendues() + fautes_convention():
        trouve[k] += 1
        details[k] = d
    ecr = ecrivains_tous()
    for e in ecr:
        k = f"code · {e['fichier']} · {e['fonction']} · {e['motif']}"
        trouve[k] += 1
        details[k] = f":{e['ligne']} {e['source']}"
    print(f"     {len(ecr)} écritures de « L/… » hors du formateur dans le code expédié ; {sum(trouve.values()) - len(ecr)} fautes rendues ou de convention")
    RG.controler(chk, NOM, dict(trouve), lambda k: f"{k} — {details.get(k, '')}")
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info).splitlines()[0][:200] if str(info) else "")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
