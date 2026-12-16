# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « le point décimal » côté ÉCRAN, ROUTEUR et MOTEUR (lot DH, classe 4 ; plan G2, K4.1 à K4.9).

Les moteurs composaient leurs textes au point (« {x:g} », « {x:.2f} », « {x!r} ») et cinq convertisseurs posés après coup
les rattrapaient, chacun sur sa surface : un texte arrivé par un autre chemin gardait son point (« direction (1.00 ;
0.00) », « γQ = 1.5 », « portée 650.5 cm », « reçu -20.0 », « 0:0.5 ; 1:0.25 », « ELS bureau k = 141.2 »).

CE QUE LA GARDE LIT, par le ROUTEUR comme l'écran (tests/outils_gardes/rejeu.py) — le texte visible, la VALEUR et le TEXTE
INDICATIF des champs, les infobulles (title) et le <title> des dessins, les messages :
1. chaque cas de tests/reference_refonte/cas.py des 20 modules (chaque pas, chaque élément activé, chaque sélecteur
   annoncé), et la note PDF de chaque cas de RÉFÉRENCE des 12 modules qui en font ;
2. les 3 bibliothèques : chaque rubrique (ses défauts), plus les poutres et plaques des cas de la notation de la flèche ;
3. une saisie décimale tapée EN FRANÇAIS (« b + 0,5 ») dans CHAQUE champ numérique de chaque module (depuis la note neuve
   et la fin de chaque cas de référence ; un champ répété ne compte qu'une fois), l'écran relu — et la note PDF pour la
   première saisie de chaque champ ; le Prix des grues avec son carnet (sans lui, aucun champ) ;
4. les REFUS provoqués : « −20 » dans chaque champ numérique, « 2,5 » dans chaque champ entier ;
5. les états PROVOQUÉS (``PROVOQUES``) : soudures (plan K4.1) — « ELS bureau k = … » (« C1 en ELS », bouton « k Eurocode » :
   la ligne des lectures comparées), une gorge de 2,5 mm, des tronçons de 37,5 mm, une pénétration de 6,125 mm (écran et
   note), une note abîmée (g = 9,8 N/kg) ; plancher (plan K4.2) — le champ « Parts C.1 » tapé à la française (« 0:0,5 ;
   1:0,25 ») : un REFUS est une faute de la classe.
LE JUGE : la règle du point de tests/outils_gardes/regle_point.py — ses marqueurs (§, tableau, fig., expression, classe
de boulon, produit nommé) écrits UNE fois ; tout autre « chiffres.chiffres » est une faute. Les fautes de 38a8e33 sont au
registre (tests/donnees/registres/point_decimal.json) : chacune y porte la correction du plan qui la retirera.

    /usr/bin/python3.12 tests/test_point_decimal.py            (quelques minutes : voir « Durée »)
    /usr/bin/python3.12 tests/test_point_decimal.py profil     (une passe RESTREINTE à des modules ; « bibliotheques »)
"""
import collections
import copy
import json
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from outils_gardes import registre as RG  # noqa: E402
from outils_gardes import regle_point as RP  # noqa: E402
from outils_gardes import rejeu as RJ  # noqa: E402

NOM = "point_decimal"
OK, KO = [], []
ACTIVATIONS_MAX = 12


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:4000].replace("\n", "\n        | ")))


_DESIGNATION = re.compile(r"\d[x×]⟦|⟧[x×]\d")


def cle_faute(module: str, surface: str, ctx: str) -> str:
    """L'identité d'une faute : module, surface et le CONTEXTE du nombre en MOTS — quatre mots avant, trois après (un mot
    coupé par la fenêtre du contexte est ôté), chaque suite de chiffres écrite « # », celles du nombre fautif comprises :
    une valeur qui bouge, un résultat voisin qui change ou gagne un chiffre ne changent pas la faute — c'est la PLACE qui
    est fautive. Une DÉSIGNATION de profilé (« 114.3x6.3 ») : une seule clé par module et surface (K4.7 : une fonction
    les écrit toutes)."""
    if _DESIGNATION.search(ctx):
        return f"{module} · {surface} · désignation de profilé écrite au point (« 114.3x6.3 »)"
    norm = lambda s: re.sub(r"\d+", "#", re.sub(r"\s+", " ", s))  # noqa: E731
    i, j = ctx.index("⟦"), ctx.index("⟧")
    av, n, ap = ctx[:i], ctx[i + 1:j], ctx[j + 1:]
    mots_av = norm(av).split(" ")
    if len(av) >= RP.AVANT:                       # (la fenêtre a pu couper le premier mot)
        mots_av = mots_av[1:]
    mots_ap = norm(ap).split(" ")
    if len(ap) >= RP.APRES:                       # (et le dernier)
        mots_ap = mots_ap[:-1]
    gauche = " ".join(mots_av[-5:]) if mots_av and mots_av[-1] == "" else " ".join(mots_av[-4:])
    droite = " ".join(mots_ap[:4]) if mots_ap and mots_ap[0] == "" else " ".join(mots_ap[:3])
    return f"{module} · {surface} · {gauche.lstrip()}⟦{norm(n)}⟧{droite.rstrip()}"


class Releve:
    def __init__(self):
        self.fautes = collections.Counter()
        self.exemples = {}                            # clé → le premier cas où la faute se lit
        self.contextes = {}                           # clé → le premier contexte lu, tel quel
        self.lus = 0

    def lire(self, module: str, ou: str, items):
        """``items`` : [(chemin, surface, texte)]."""
        for _ch, surface, t in items:
            self.lus += 1
            for _n, ctx in RP.fautes(t):
                k = cle_faute(module, surface, ctx)
                self.fautes[k] += 1
                self.exemples.setdefault(k, ou)
                self.contextes.setdefault(k, ctx)


def _decimale(champ) -> str:
    """La saisie décimale tapée en français : b + 0,5 (b − 0,5 au-delà du maximum ; 1,5 pour un champ vide)."""
    from api_web import commun as C
    b = C.lire_nombre(champ["valeur"]) if champ["valeur"] else None
    p = 1.5 if b is None else b + 0.5
    mx = C.lire_nombre(champ["max"]) if champ["max"] else None
    mn = C.lire_nombre(champ["min"]) if champ["min"] else None
    if mx is not None and p > mx:
        p = (b if b is not None else mx) - 0.5
    if mn is not None and p < mn:
        p = mn + 0.5
    return C.nb(p, 6)


# les états PROVOQUÉS : (module, cas de départ — None : la note neuve —, chemin, valeur tapée, ce qui est provoqué) ; une
# provocation en PLUSIEURS pas : le chemin est la liste des pas [(chemin, valeur), …] et la valeur None ;
# soudures (plan K4.1) : la ligne des lectures comparées, une gorge sous les 3 mm, des tronçons, une pénétration ;
# plancher (plan K4.2) : le champ « Parts C.1 » tapé à la française (un REFUS est lui-même une faute de la classe)
PROVOQUES = [
    ("soudures", "C1 en ELS", ["methode", "k_eurocode"], "1", "« k Eurocode » (la ligne des lectures comparées)"),
    ("soudures", "soudure discontinue (tronçons)", ["params", "troncons", "l"], "37,5", "tronçons de 37,5 mm"),
    ("soudures", "soudure discontinue (tronçons)", ["params", "a"], "2,5", "gorge de 2,5 mm (sous les 3 mm)"),
    ("soudures", "C3 sur poteau HEA, pénétration partielle", ["params", "p"], "6,125", "pénétration de 6,125 mm"),
    ("plancher", None, ["plancher", "hourdis", "parts_annexe_C"], "0:0,5 ; 1:0,25", "« Parts C.1 » tapé à la française"),
    # (constat de relecture du 16/12/2026 : « direction (1.00 ; 0.00) » s'atteint en trois pas — un cordon seul, en ligne)
    ("soudures", None, [(["config"], "C2"), (["params", "deux_cordons"], False)], None,
     "C2, un seul cordon : les cordons alignés et la « direction (…) » de leur axe"),
    ("soudures", None, [(["config"], "C3"), (["params", "deux_cordons"], False), (["efforts", "N"], "0")], None,
     "C3, un seul cordon : les cordons alignés et la « direction (…) » de leur axe"),
]


def releve_complet(R: Releve, modules=None, progres=print) -> None:
    from api_web import registre as REG
    M = RJ.cas_reference()
    notes = RJ.notes_pdf()
    t00 = time.time()
    for cle in [m for m in (modules or REG.cles()) if m in REG.cles()]:
        departs = [("note neuve", None)]
        for case in M.CAS.get(cle, []):
            nom = f"{cle} · {case['nom']}"
            etat, rep, reps = RJ.rejouer(cle, case["pas"])
            for i, r in enumerate(reps[:-1]):
                R.lire(cle, nom, RJ.lus({k: r.get(k) for k in ("message", "erreur")}, f"pas{i}"))
            if rep is None:
                continue
            R.lire(cle, nom, RJ.lus(rep, "fin"))
            if not rep.get("ok") or etat is None:
                continue
            tout = "".join(str(rep.get(k) or "") for k in ("donnees", "elements", "resultat", "volets"))
            for k in range(min(tout.count("data-activer="), ACTIVATIONS_MAX)):
                a = RJ.req(cle, {"action": "activer", "etat": copy.deepcopy(etat), "index": k})
                R.lire(cle, nom, RJ.lus(a, f"activer{k}"))
            if case.get("selecteurs"):
                roles = list(dict.fromkeys(re.findall(r'data-pk="([^"]+)"', str(rep.get("resultat") or "") + str(rep.get("donnees") or ""))))
                for role in roles[:30]:
                    import html as _h
                    s = RJ.req(cle, {"action": "selecteur", "etat": copy.deepcopy(etat), "role": _h.unescape(role)})
                    R.lire(cle, nom, RJ.lus({"html": s.get("html"), "erreur": s.get("erreur")}, f"sel:{role}"))
            if case["sorte"] == M.REF:
                departs.append((case["nom"], etat))
                if cle in notes:
                    R.lire(cle, nom, [(ch, "note", t) for ch, t in RJ.note(cle, etat)])
        # ---- les saisies tapées en français, et les refus provoqués
        vus = set()
        for nom_d, etat0 in departs:
            base = RJ.req(cle, {"action": "nouveau"} if etat0 is None else {"action": "calculer", "etat": etat0})
            if not base.get("ok"):
                continue
            etat0 = base["etat"]
            for chemin, ch in RJ.champs(base).items():
                g = RJ.gabarit(chemin)
                if ch["verrou"] or g in vus:
                    continue
                vus.add(g)
                essais = [("2,5", "entier refusé")] if ch["sorte"] == "entier" else [(_decimale(ch), "décimale"), ("-20", "négatif")]
                for valeur, quoi in essais:
                    r = RJ.req(cle, {"action": "modifier", "etat": copy.deepcopy(etat0), "chemin": chemin.split("/"), "valeur": valeur})
                    ou = f"{cle} · saisie {chemin} = « {valeur} » ({quoi}, depuis « {nom_d} »)"
                    R.lire(cle, ou, RJ.lus(r, "saisie"))
                    if quoi == "décimale" and cle in notes and r.get("ok") and not r.get("message"):
                        R.lire(cle, ou, [(c, "note", t) for c, t in RJ.note(cle, r["etat"])])
        progres(f"     {cle} : {time.time() - t00:.0f} s")
    # ---- les états PROVOQUÉS (écran, et la note quand la saisie passe) ; un refus d'une saisie à la française : une faute
    for cle, depart, chemin, valeur, quoi in PROVOQUES:
        if modules is not None and cle not in modules:
            continue
        if depart is None:
            etat = RJ.req(cle, {"action": "nouveau"})["etat"]
        else:
            etat, _rep, _ = RJ.rejouer(cle, next(c for c in M.CAS[cle] if c["nom"] == depart)["pas"])
        pas = chemin if valeur is None else [(chemin, valeur)]
        for ch_, v_ in pas:
            r = RJ.req(cle, {"action": "modifier", "etat": etat, "chemin": ch_, "valeur": v_})
            if not r.get("ok") or r.get("message"):
                break
            etat = r.get("etat", etat)
        ou = f"{cle} · {depart or 'note neuve'} + {quoi}"
        R.lire(cle, ou, RJ.lus(r, "provoque"))
        if not r.get("ok") or r.get("message"):
            k = f"{cle} · saisie · {quoi} : REFUSÉE"
            R.fautes[k] += 1
            R.exemples.setdefault(k, f"{ou} → {str(r.get('erreur') or r.get('message'))[:150]}")
        elif cle in notes:
            R.lire(cle, ou, [(c, "note", t) for c, t in RJ.note(cle, r["etat"])])
    # la note ABÎMÉE des soudures : un g que l'écran ne propose pas (le refus répète la valeur)
    if modules is None or "soudures" in modules:
        etat, _rep, _ = RJ.rejouer("soudures", next(c for c in M.CAS["soudures"] if c["nom"] == "C1 en ELS")["pas"])
        abimee = copy.deepcopy(etat)
        abimee["cas"][0]["methode"]["g"] = 9.8
        r = RJ.req("soudures", {"action": "calculer", "etat": abimee})
        R.lire("soudures", "soudures · note abîmée (g = 9,8 N/kg)", RJ.lus(r, "abimee"))
    # ---- les bibliothèques : chaque rubrique (ses défauts), et les cas de la notation de la flèche
    if modules is not None and "bibliotheques" not in modules:
        progres(f"     états provoqués : {time.time() - t00:.0f} s")
        return
    import importlib
    from api_web import routeur as RO
    for bib, mod in RO.BIBLIOTHEQUES.items():
        for rub in importlib.import_module(mod).CLES:
            r = RJ.req(None, {"action": "consulter", "bibliotheque": bib, "rubrique": rub})
            R.lire(f"bibliothèque {bib}", f"bibliothèque {bib} · {rub}", RJ.lus(r, rub))
    with open(os.path.join(RACINE, "tests", "donnees", "barre_extremes_exacts.json"), encoding="utf-8") as f:
        ex = json.load(f)["cas"]
    for k, c in ex.items():
        if k.startswith("bibliotheque/"):
            r = RJ.req(None, {"action": "consulter", "bibliotheque": "autres", "rubrique": "poutres", "params": c["params"]})
            R.lire("bibliothèque autres", f"bibliothèque autres · {k}", RJ.lus(r, k))
    for prm in ({"a": 4, "b": 1, "t": 200, "bx0": "A", "bxa": "A", "by0": "L", "byb": "L", "g": "w"},
                {"a": 3, "b": 2, "g": "w"}, {"a": 4, "b": 1.5, "t": 10.5, "q": 2.5, "g": "M"}):
        r = RJ.req(None, {"action": "consulter", "bibliotheque": "autres", "rubrique": "plaques", "params": prm})
        R.lire("bibliothèque autres", f"bibliothèque autres · plaques {prm}", RJ.lus(r, "plaques"))
    progres(f"     états provoqués et bibliothèques : {time.time() - t00:.0f} s")


def main(argv) -> int:
    t0 = time.time()
    for t, att in RP.CAS:
        vu = [n for n, _ in RP.fautes(t)]
        chk(f"la règle du point : « {t} » → {att or 'aucune faute'}", vu == att, vu)
    R = Releve()
    modules = [a for a in argv if not a.startswith("-")] or None
    releve_complet(R, modules)
    print(f"     {R.lus} textes lus ; {sum(R.fautes.values())} nombres à point en {len(R.fautes)} fautes distinctes")
    # (une passe restreinte — « tests/test_point_decimal.py profil bibliotheques » — ne juge que ses modules)
    dans = None if modules is None else (lambda k: k.split(" · ", 1)[0].replace("bibliothèque ", "bibliotheques ").split(" ")[0] in modules)
    RG.controler(chk, NOM, dict(R.fautes), lambda k: f"{k}   [{R.exemples.get(k, '')[:120]}]", perimetre=dans)
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info).splitlines()[0][:200] if str(info) else "")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
