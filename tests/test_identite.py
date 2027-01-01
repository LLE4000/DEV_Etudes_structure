#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Le TÉMOIN D'IDENTITÉ du site (étape 2 de la migration vers le seul site, 27/12/2026) — docs/TESTS.md.

La réorganisation du code (retirer Streamlit, une bibliothèque par sujet, les doublons, les dossiers) ne doit RIEN changer
à ce que le site rend. Ce témoin le prouve : pour chaque module, pour les bibliothèques et pour la page « Paramètres », des
milliers de requêtes du routeur — chaque cas de référence, UN geste depuis chacun (chaque champ, chaque menu, chaque
bouton), des marches de vingt gestes tirés au sort — et l'empreinte de CHAQUE réponse, entière : fragments HTML, dessins,
état, messages, fichiers, notes PDF (le texte et les pixels de chaque page). Parcours et empreintes sont dans
``tests/identite/<clé>.json`` ; ``tests/identite/parcours.py`` dit leur forme.

UNE SUITE PAR TÉMOIN : ``tests/test_identite_<clé>.py`` (toutes pareilles : ``SUITE``) rejoue le témoin d'UN module — le
lanceur ne rejoue ainsi que les modules dont le code a changé, et les joue de front. Celle-ci porte les contrôles
d'ENSEMBLE, les mutations et les outils :

    /usr/bin/python3.12 tests/test_identite.py                   # l'ensemble et les mutations (dix secondes)
    /usr/bin/python3.12 tests/test_identite_dalle.py             # le témoin d'un module
    IDENTITE_J=3 /usr/bin/python3.12 tests/test_identite.py --tout          # tous les témoins, trois de front
    … tests/test_identite.py dalle poutre       # ces témoins (un module, « bibliotheques », « gabarits »)
    … --contre <autre arbre> [--max 3] [clés]   # chaque écart AU CARACTÈRE PRÈS : le pas rejoué ici et dans l'autre arbre
    … --regeler --raison "…" [clés]             # un changement VOULU : mêmes parcours, empreintes refaites
    … --geler --raison "…" [clés]               # de NOUVEAUX parcours (un écran a gagné un champ, un module est né)
    … --deux-fois [clés]                        # chaque parcours DEUX FOIS de suite : une réponse qui change dépend de ce qui a
                                                # été calculé avant (à jouer quand le code gagne une mémoire de calcul)
    … --mutations                               # les seules mutations (le témoin rougit)

CE QUI EST CONTRÔLÉ
- chaque module du registre, les bibliothèques et les gabarits ont leur témoin et sa suite, et rien d'autre ;
- chaque témoin porte mille réponses au moins, et chaque réponse rejouée a l'empreinte posée — sinon l'écart est CLASSÉ :
  ce qui se LIT change (un mot, un nombre), ou seulement le balisage, un dessin, l'état ; d'une note PDF : son texte, ou
  seulement son rendu ;
- chaque champ et chaque choix des écrans de départ est touché par un pas (un champ né depuis le gel se voit) ;
- les versions (Python, pymupdf, reportlab) sont celles du gel : une autre lecture des PDF ne prouve rien des notes ;
- le témoin ROUGIT : six mutations (un nombre écrit par le moteur, une classe CSS, l'état, un mot d'une note, un trait
  d'une note, une réponse qui dépend de ce qui a été demandé avant) sont vues et bien classées.

UN REGEL EST ÉCRIT : ``--regeler`` et ``--geler`` exigent ``--raison`` ; la raison, le commit et la MESURE de ce qui a
changé (réponses, parcours où ce qui se lit change, notes dont le texte change, notes dont seul le rendu change) restent dans
le fichier (« regels »). Une entorse à l'identité se décide, elle ne se glisse pas.

Avec des clés, ``--tout``, ``--geler``, ``--regeler`` ou ``--contre``, chaque module est rejoué par un ENFANT (un processus
Python ordinaire) ; ``--contre`` rejoue un autre arbre avec LES OUTILS DE CELUI-CI (``identite`` chargé d'ici, le reste
de là-bas)."""
import concurrent.futures
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "tests"))
from identite import parcours as P  # noqa: E402 — ne charge rien du dépôt : il sert aussi à rejouer un autre arbre

OK, KO = [], []
MINIMUM = 1000                # les réponses qu'un témoin porte au moins (« des milliers de cas par module »)
TETE = ("Témoin d'identité (tests/test_identite.py, docs/TESTS.md) : des parcours de requêtes du routeur et l'empreinte de "
        "chaque réponse. Ne s'édite pas à la main : --regeler (mêmes parcours) ou --geler (nouveaux), avec --raison.")
PREFIXE = "test_identite_"
# la suite d'un témoin : le même texte pour chaque module (son nom est dans celui du fichier)
SUITE = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Le témoin d'identité d'UN module, celui que le nom de ce fichier dit (tests/test_identite.py, docs/TESTS.md). Une suite
par module, toutes pareilles : le lanceur ne rejoue que celles dont le module a changé."""
import sys

from test_identite import suite_du_module

sys.exit(suite_du_module(__file__))
'''


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:6000].replace("\n", "\n        | ")), flush=True)


def charger(arbre: str):
    """``outils_gardes.rejeu`` de l'arbre à rejouer, la date des notes figée AVANT tout module de cet arbre."""
    sys.path[:0] = [arbre, os.path.join(arbre, "tests")]
    from outils_notes import date_figee
    date_figee.poser()
    from outils_gardes import rejeu
    return rejeu


def versions() -> dict:
    import pymupdf
    import reportlab
    return {"python": sys.version.split()[0], "pymupdf": pymupdf.__version__, "reportlab": reportlab.__version__}


def toutes_les_cles() -> list:
    sys.path.insert(0, RACINE)
    from api_web import registre
    return list(registre.cles()) + list(P.PSEUDO)


def fichier_suite(cle: str) -> str:
    return os.path.join(RACINE, "tests", f"{PREFIXE}{cle}.py")


# ====================================================================== rejouer, poser, détailler UN témoin
def _comptes(parcours: list) -> dict:
    return {"parcours": len(parcours), "reponses": sum(len(p["h"]) for p in parcours),
            "notes": sum(P.est_note(un) for p in parcours for un in p.get("pas", []))}


def _ecarts(RJ, cle: str, parcours: list) -> list:
    """Chaque parcours dont une réponse n'a plus son empreinte : {"parcours", "sorte", "depart", "pas": [(rang, pas, posée,
    vue)], "lu" (ce qui se lit est resté le même), "instable", "notes_texte", "notes_rendu"}. Un tel parcours est rejoué UNE
    SECONDE FOIS, pour ce qui s'y lit ; s'il ne rend pas alors les mêmes réponses, il est INSTABLE : la réponse dépend de
    ce qui a été calculé avant dans le processus (27/12/2026 : la mémoire des M_cr, trouvée ainsi)."""
    out = []
    for i, p in enumerate(parcours):
        vu = P.photographier(RJ, cle, p, lu=False)["h"]
        pas = p.get("pas") or [["q"]] * max(len(p["h"]), len(vu))
        autres = [(j, pas[j] if j < len(pas) else None, a, b) for j, (a, b) in enumerate(itertools.zip_longest(p["h"], vu)) if a != b]
        if autres:
            encore = P.photographier(RJ, cle, p)
            notes = [(a, b) for _j, un, a, b in autres if un and P.est_note(un) and a and b]
            out.append({"parcours": i, "sorte": p["sorte"], "depart": p["depart"], "pas": autres,
                        "lu": encore["lu"] == p["lu"], "instable": encore["h"] != vu,
                        "notes_texte": sum(a[:5] != b[:5] for a, b in notes), "notes_rendu": sum(a[:5] == b[:5] for a, b in notes)})
    return out


def controler(RJ, cle: str, _options: dict) -> dict:
    donnees = P.lire(cle)
    return {"comptes": _comptes(donnees["parcours"]), "versions": donnees.get("versions"),
            "ecarts": _ecarts(RJ, cle, donnees["parcours"]), "non_touches": P.non_touches(RJ, cle, donnees["parcours"])}


def _instables(RJ, cle: str, parcours: list) -> list:
    """[(rang du parcours, sorte, départ, rang du pas, pas)] : les réponses qui changent quand le parcours est rejoué DEUX FOIS de
    suite. Un parcours vert à l'empreinte peut en cacher une : ``_ecarts`` ne rejoue que ceux dont une réponse a changé (le
    01/01/2027 : « σ sans C2 » d'une raideur décochée restait à l'écran du SAF, selon ce qu'on avait coché avant)."""
    out = []
    for i, p in enumerate(parcours):
        un, de = (P.photographier(RJ, cle, p, lu=False)["h"] for _ in range(2))
        pas = p.get("pas") or [["q"]] * len(un)
        out += [(i, p["sorte"], p["depart"], j, pas[j]) for j, (a, b) in enumerate(itertools.zip_longest(un, de)) if a != b]
    return out


def deux_fois(RJ, cle: str, _options: dict) -> dict:
    parcours = P.lire(cle)["parcours"]
    return {"comptes": _comptes(parcours), "instables": _instables(RJ, cle, parcours)}


def geler(RJ, cle: str, options: dict) -> dict:
    """Pose le témoin d'un module (``--geler`` : de nouveaux parcours ; ``--regeler`` : les mêmes) et MESURE le regel."""
    from outils_notes import date_figee
    ancien = P.lire(cle) if os.path.exists(P.fichier(cle)) else None
    if options["action"] == "regeler":
        parcours = [{k: p[k] for k in ("sorte", "depart", "pas") if k in p} for p in ancien["parcours"]]
    else:
        parcours = P.explorer(RJ, cle)
    for p in parcours:
        p.update(P.photographier(RJ, cle, p))

    def git(*a):
        return subprocess.run(["git", *a], cwd=RACINE, capture_output=True, text=True).stdout
    # « modifies » : le CODE qui n'était pas celui du commit au moment du gel (ni les tests, ni les documents, ni le site construit)
    modifies = sorted(nom for ligne in git("status", "--porcelain").splitlines() for nom in [ligne[3:].split(" -> ")[-1].strip('"')]
                      if not nom.startswith(("tests/", "docs/", "site/web/")))
    acte = {"date": date_figee.DATE0.today().isoformat(), "raison": options["raison"], "commit": git("rev-parse", "HEAD").strip(),
            "modifies": modifies[:40]}
    regels = list((ancien or {}).get("regels", []))
    if ancien is not None:
        mesure = {"nouveaux_parcours": options["action"] == "geler"}
        if options["action"] == "regeler":
            paires = list(zip(ancien["parcours"], parcours))
            notes = [(a, b) for av, ap in paires for un, a, b in zip(av.get("pas", []), av["h"], ap["h"]) if P.est_note(un) and a != b]
            mesure.update(reponses=sum(a != b for av, ap in paires for a, b in itertools.zip_longest(av["h"], ap["h"])),
                          parcours_lus_autrement=sum(av["lu"] != ap["lu"] for av, ap in paires),
                          notes_texte=sum(a[:5] != b[:5] for a, b in notes), notes_rendu=sum(a[:5] == b[:5] for a, b in notes))
        regels.append(dict(acte, **mesure))
    P.ecrire(cle, {"_": TETE, "gel": (ancien or {}).get("gel") if options["action"] == "regeler" else acte,
                   "versions": versions(), "graine": P.GRAINE, "comptes": _comptes(parcours), "regels": regels}, parcours)
    return {"comptes": _comptes(parcours), "regel": regels[-1] if ancien is not None else None}


def _depuis(p: dict, j: int) -> int:
    """Le premier pas à rejouer pour obtenir la réponse du pas ``j`` (un balayage repart du départ à chaque geste)."""
    if p["sorte"] != "balayage":
        return 0
    while j > 0 and p["pas"][j][0] in ("n", "ng"):
        j -= 1
    return j


def detailler(RJ, cle: str, options: dict) -> dict:
    """Les réponses ENTIÈRES (``parcours.canon``, une note PDF avec le texte de ses pages) des pas demandés : {« i/j »}."""
    donnees, out = P.lire(cle), {}
    for i, j in options["quoi"]:
        p = donnees["parcours"][i]
        debut = _depuis(p, j)
        court = dict(p, pas=p["pas"][debut:j + 1]) if p["sorte"] != "cas" else p
        for k, _un, rep in P.jouer(RJ, cle, court):
            if k == (j - debut if p["sorte"] != "cas" else j):
                out[f"{i}/{j}"] = {"h": P.empreinte(rep), "canon": P.canon(rep, detail=True)}
    return out


def enfant(argv) -> int:
    action, cle, sortie = argv[:3]
    options = {"action": action, "raison": "", "arbre": RACINE, "quoi": []}
    for nom, valeur in zip(argv[3::2], argv[4::2]):
        options[nom.lstrip("-")] = json.loads(valeur) if nom == "--quoi" else valeur
    RJ = charger(options["arbre"])
    t0 = time.time()
    actions = {"controler": controler, "geler": geler, "regeler": geler, "detailler": detailler, "deux_fois": deux_fois}
    rendu = actions[action](RJ, cle, options)
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump(dict(rendu, duree=round(time.time() - t0, 1)), f, ensure_ascii=False)
    return 0


def lancer(action: str, cles: list, extra=lambda cle: ()) -> dict:
    """{clé: ce que l'enfant a rendu, ou {"erreur"}} — ``IDENTITE_J`` enfants de front, les plus gros témoins d'abord."""
    dossier = tempfile.mkdtemp(prefix="identite_")
    env = dict(os.environ, OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS", "1"))

    def un(cle):
        sortie = os.path.join(dossier, f"{cle}.json")
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--enfant", action, cle, sortie, *extra(cle)],
                           capture_output=True, text=True, env=env)
        if p.returncode != 0 or not os.path.exists(sortie):
            return {"erreur": (p.stderr or p.stdout or "")[-1500:]}
        with open(sortie, encoding="utf-8") as f:
            return json.load(f)

    ordre = sorted(cles, key=lambda c: -os.path.getsize(P.fichier(c)) if os.path.exists(P.fichier(c)) else 0)
    with concurrent.futures.ThreadPoolExecutor(max(1, int(os.environ.get("IDENTITE_J", "1")))) as pool:
        rendus = dict(zip(ordre, pool.map(un, ordre)))
    return {c: rendus[c] for c in cles}


# ====================================================================== le verdict d'un témoin, celui de l'ensemble
def _dire(cle: str, ecarts: list) -> str:
    """Les écarts d'un module, en clair : le compte, le classement, les cinq premiers pas."""
    n = sum(len(e["pas"]) for e in ecarts)
    lus = sum(not e["lu"] for e in ecarts)
    lignes = [f"{n} réponse(s) sur {len(ecarts)} parcours ; ce qui se LIT change dans {lus} parcours"
              + (f", seuls le balisage, un dessin ou l'état dans {len(ecarts) - lus}" if len(ecarts) - lus else "")
              + f" ; notes PDF : {sum(e['notes_texte'] for e in ecarts)} dont le texte change, "
                f"{sum(e['notes_rendu'] for e in ecarts)} dont seul le rendu change"]
    instables = sum(e["instable"] for e in ecarts)
    if instables:
        lignes.append(f"{instables} parcours INSTABLE(S) : rejoué deux fois de suite, il ne rend pas deux fois les mêmes réponses — elles "
                      "dépendent de ce qui a été calculé AVANT dans le processus. Un défaut du code, à chercher avant tout regel.")
    for e in ecarts[:5]:
        j, un, pose, vu = e["pas"][0]
        lignes.append(f"- {e['sorte']} · {e['depart'][:70]} · pas {j} {json.dumps(un, ensure_ascii=False)[:90]} : posée {pose}, vue {vu}"
                      + (f" (+ {len(e['pas']) - 1} autres pas)" if len(e["pas"]) > 1 else ""))
    return "\n".join(lignes + [f"le détail : tests/test_identite.py --contre <arbre de référence> {cle}"])


def verdict(cle: str, r: dict) -> None:
    """Les quatre contrôles d'un témoin rejoué (ce que ``controler`` a rendu)."""
    if "erreur" in r:
        chk(f"{cle} : le témoin se rejoue", False, r["erreur"])
        return
    c, ici = r["comptes"], versions()
    chk(f"{cle} : au moins {MINIMUM} réponses posées ({c['reponses']} sur {c['parcours']} parcours, dont {c['notes']} notes PDF)",
        c["reponses"] >= MINIMUM)
    chk(f"{cle} : les versions sont celles du gel (Python, pymupdf, reportlab)", r["versions"] == ici, f"{r['versions']} → {ici}")
    chk(f"{cle} : chaque réponse rejouée a l'empreinte posée ({c['reponses']} réponses, {r['duree']} s)", not r["ecarts"],
        _dire(cle, r["ecarts"]) if r["ecarts"] else "")
    chk(f"{cle} : chaque champ et chaque choix des écrans de départ est touché par un pas", not r["non_touches"],
        f"{len(r['non_touches'])} jamais touché(s) — poser de nouveaux parcours (--geler) : {r['non_touches'][:20]}")


def fin(t0: float) -> int:
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info).splitlines()[0][:200] if str(info) else "")
    return 1 if KO else 0


def suite_du_module(fichier: str) -> int:
    """La suite d'UN témoin (``tests/test_identite_<clé>.py``), rejoué dans CE processus : le lanceur suit ce que ce module
    charge, et ne rejoue son témoin que si cela a changé."""
    cle, t0 = os.path.basename(fichier)[len(PREFIXE):-len(".py")], time.time()
    rendu = controler(charger(RACINE), cle, {})
    verdict(cle, dict(rendu, duree=round(time.time() - t0, 1)))
    return fin(t0)


def ensemble(cles: list) -> None:
    """Chaque module a son témoin et sa suite, et rien d'autre."""
    poses = sorted(f[:-len(".json")] for f in os.listdir(P.ICI) if f.endswith(".json"))
    chk(f"chaque module du registre, les bibliothèques et les gabarits ont leur témoin, et rien d'autre ({len(cles)})",
        poses == sorted(cles), sorted(set(poses) ^ set(cles)))
    suites = {}
    for f in sorted(os.listdir(os.path.join(RACINE, "tests"))):
        if f.startswith(PREFIXE) and f.endswith(".py"):
            with open(os.path.join(RACINE, "tests", f), encoding="utf-8") as g:
                suites[f[len(PREFIXE):-len(".py")]] = g.read()
    chk("chaque témoin a sa suite (tests/test_identite_<clé>.py), et rien d'autre", sorted(suites) == sorted(cles),
        sorted(set(suites) ^ set(cles)))
    chk("les suites des témoins sont toutes pareilles (le texte SUITE : la clé est dans le nom du fichier)",
        all(t == SUITE for t in suites.values()), [c for c, t in suites.items() if t != SUITE])


# ====================================================================== --contre : chaque écart au caractère près
def _ecart_texte(a: str, b: str, marge: int = 70) -> str:
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"…{a[max(0, i - marge):i]}⟦{a[i:i + marge]}⟧ → ⟦{b[i:i + marge]}⟧"


def differences(a, b, chemin: str = "", out: list = None, n: int = 8) -> list:
    """Les feuilles qui diffèrent entre deux réponses canoniques : « chemin : …avant⟦ici⟧ → ⟦là⟧ » (les ``n`` premières)."""
    out = [] if out is None else out
    if len(out) >= n or a == b:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            differences(a.get(k), b.get(k), f"{chemin}/{k}", out, n)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{chemin} : {len(a)} éléments → {len(b)}")
        for k, (x, y) in enumerate(zip(a, b)):
            differences(x, y, f"{chemin}/{k}", out, n)
    elif isinstance(a, str) and isinstance(b, str):
        out.append(f"{chemin} : {_ecart_texte(a, b)}")
    else:
        out.append(f"{chemin} : {json.dumps(a, ensure_ascii=False)[:120]} → {json.dumps(b, ensure_ascii=False)[:120]}")
    return out


def contre(arbre: str, cles: list, maxi: int) -> None:
    """Chaque écart au caractère près : les ``maxi`` premiers pas différents de chaque module, rejoués ici et là-bas."""
    vus = lancer("controler", cles)
    for cle in cles:
        ecarts = vus[cle].get("ecarts") or []
        chk(f"{cle} : rejoué sans erreur", "erreur" not in vus[cle], vus[cle].get("erreur"))
        if not ecarts:
            print(f"     {cle} : identique")
            continue
        print(f"\n===== {cle}\n{_dire(cle, ecarts)}")
        quoi = [[e["parcours"], e["pas"][0][0]] for e in ecarts[:maxi]]
        demande = ("--quoi", json.dumps(quoi))
        ici = lancer("detailler", [cle], lambda c, d=demande: d)[cle]
        la = lancer("detailler", [cle], lambda c, d=demande: (*d, "--arbre", arbre))[cle]
        for e in ecarts[:maxi]:
            k = f"{e['parcours']}/{e['pas'][0][0]}"
            x, y = la.get(k), ici.get(k)
            print(f"--- {e['sorte']} · {e['depart'][:70]} · pas {e['pas'][0][0]} {json.dumps(e['pas'][0][1], ensure_ascii=False)[:110]}")
            if not x or not y:
                print("    (le pas n'a pas pu être rejoué :", (la.get("erreur") or ici.get("erreur") or "")[-300:], ")")
                continue
            print(f"    l'autre arbre redonne l'empreinte posée : {'oui' if x['h'] == e['pas'][0][2] else 'NON (' + x['h'] + ')'}")
            for ligne in differences(x["canon"], y["canon"]):
                print("    " + ligne[:520])


# ====================================================================== le témoin ROUGIT (six mutations)
def mutations(RJ) -> None:
    """Le témoin voit et CLASSE six changements, posés à sa seule porte (``RJ.req``) ou dans l'écriture des nombres."""
    import base64
    import pymupdf
    from api_web import commun as C
    req0, fr0 = RJ.req, C.fr

    def avec(muter):
        def req(cle, q):
            rep = req0(cle, q)
            muter(rep)
            return rep
        return req

    def classe(rep):
        if isinstance(rep.get("donnees"), str):
            rep["donnees"] = rep["donnees"].replace('class="', 'class="x ', 1)

    def etat(rep):
        if isinstance(rep.get("etat"), dict):
            rep["etat"]["_x"] = 1

    def mot(page):
        page.insert_text((60, 60), "x")

    def trait(page):
        page.draw_line((50, 50), (90, 50))

    def pdf(geste):
        def muter(rep):
            f = rep.get("fichier") or {}
            if isinstance(f.get("base64"), str):
                with pymupdf.open(stream=base64.b64decode(f["base64"]), filetype="pdf") as doc:
                    geste(doc[0])
                    f["base64"] = base64.b64encode(doc.tobytes()).decode()
        return muter

    def court(cle, sortes, n=40):
        return [dict(p, pas=p["pas"][:n], h=p["h"][:n]) for p in P.lire(cle)["parcours"] if p["sorte"] in sortes][:2]

    ecran, notes = court("enrobage", ("balayage",)), court("soudures", ("balayage",), 6)
    for cle, liste in (("enrobage", ecran), ("soudures", notes)):
        for p in liste:                                   # (``lu`` d'un parcours COURT n'est pas posée : refaite ici, sans mutation)
            p["lu"] = P.photographier(RJ, cle, p)["lu"]
    chk("mutation : sans rien changer, les parcours courts de l'essai sont identiques (le témoin de l'essai)",
        not _ecarts(RJ, "enrobage", ecran) and not _ecarts(RJ, "soudures", notes))

    def plus_un(x, *a, **k):
        return fr0(x + 1 if isinstance(x, (int, float)) and not isinstance(x, bool) else x, *a, **k)
    for nom, muter, lu_change in (("un nombre écrit par le moteur (commun.fr, + 1)", None, True),
                                  ("une classe CSS de plus dans les données", classe, False),
                                  ("une clé de plus dans l'état", etat, False)):
        try:
            if muter is None:
                C.fr = plus_un
            else:
                RJ.req = avec(muter)
            e = _ecarts(RJ, "enrobage", ecran)
        finally:
            RJ.req, C.fr = req0, fr0
        chk(f"mutation : {nom} — vue, et classée « ce qui se lit {'change' if lu_change else 'ne change pas'} »",
            bool(e) and all(x["lu"] != lu_change for x in e), [(x["parcours"], len(x["pas"]), x["lu"]) for x in e])
    for nom, geste, texte in (("un mot de plus dans une note PDF", mot, True), ("un trait de plus dans une note PDF", trait, False)):
        try:
            RJ.req = avec(pdf(geste))
            e = _ecarts(RJ, "soudures", notes)
        finally:
            RJ.req = req0
        chk(f"mutation : {nom} — vue, et classée « {'le texte change' if texte else 'seul le rendu change'} »",
            bool(e) and all((x["notes_texte"] > 0) == texte and (x["notes_rendu"] > 0) != texte for x in e),
            [(x["parcours"], x["notes_texte"], x["notes_rendu"]) for x in e])

    # une réponse qui dépend de ce qui a été demandé AVANT (ici : la première fois seulement) est dite INSTABLE
    deja = set()

    def premiere_fois(cle, q):
        rep, k = req0(cle, q), json.dumps(q, sort_keys=True, ensure_ascii=False)
        if k not in deja and isinstance(rep.get("etat"), dict):
            rep["etat"]["_x"] = 1
        deja.add(k)
        return rep
    try:
        RJ.req = premiere_fois
        e = _ecarts(RJ, "enrobage", ecran)
        deja.clear()
        seules = _instables(RJ, "enrobage", ecran)
    finally:
        RJ.req = req0
    chk("mutation : une réponse qui n'est pas la même la seconde fois — vue, et le parcours est dit INSTABLE",
        bool(e) and all(x["instable"] for x in e) and "INSTABLE" in _dire("enrobage", e), [(x["parcours"], x["instable"]) for x in e])
    chk("… et « --deux-fois » la voit, sans empreinte posée ; rien à dire des mêmes parcours sans elle",
        bool(seules) and not _instables(RJ, "enrobage", ecran), seules[:3])

    # l'empreinte d'une note là où une réponse la porte : « fichier » (un module), « editeur.fichier » (l'éditeur de section)
    def note(geste=None):
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((60, 100), "Section quelconque")
            if geste:
                geste(page)
            return base64.b64encode(doc.tobytes()).decode()
    for ou, porter in (("fichier", lambda b: {"ok": True, "fichier": {"nom": "n.pdf", "base64": b}}),
                       ("editeur.fichier", lambda b: {"ok": True, "editeur": {"fichier": {"nom": "n.pdf", "base64": b}}})):
        h0, h_mot, h_trait = (P.empreinte(porter(note(g))) for g in (None, mot, trait))
        chk(f"l'empreinte d'une note PDF portée par « {ou} » : cinq chiffres pour son texte, cinq pour le reste",
            h0[:5] != h_mot[:5] and h0[:5] == h_trait[:5] and h0[5:] != h_trait[5:], (h0, h_mot, h_trait))


# ====================================================================== la suite
def main(argv) -> int:
    if argv[:1] == ["--enfant"]:
        return enfant(argv[1:])
    t0 = time.time()
    options = {a: argv[i + 1] if i + 1 < len(argv) else "" for i, a in enumerate(argv) if a in ("--raison", "--contre", "--max")}
    valeurs = set(options.values())
    choisis = [a for a in argv if not a.startswith("--") and a not in valeurs]
    cles = toutes_les_cles()
    chk("les modules demandés sont au registre (ou « bibliotheques », « gabarits »)", set(choisis) <= set(cles), sorted(set(choisis) - set(cles)))
    voulus = [c for c in (choisis or cles) if c in cles]
    if "--geler" in argv or "--regeler" in argv:
        action = "geler" if "--geler" in argv else "regeler"
        chk(f"« --{action} » porte sa raison (--raison \"…\") : un regel est écrit, avec sa mesure", bool(options.get("--raison", "").strip()))
        if not KO:
            for cle, r in lancer(action, voulus, lambda c: ("--raison", options["--raison"])).items():
                chk(f"{cle} : témoin posé ({r.get('comptes')}, {r.get('duree')} s)", "erreur" not in r, r.get("erreur"))
                if r.get("regel"):
                    print("        regel :", json.dumps({k: v for k, v in r["regel"].items() if k != "modifies"}, ensure_ascii=False))
                if "erreur" not in r and not os.path.exists(fichier_suite(cle)):
                    with open(fichier_suite(cle), "w", encoding="utf-8") as f:
                        f.write(SUITE)                    # (un module né : sa suite avec son témoin)
    elif "--mutations" in argv:
        mutations(charger(RACINE))
    elif "--deux-fois" in argv:
        for cle, r in lancer("deux_fois", [c for c in voulus if os.path.exists(P.fichier(c))]).items():
            chk(f"{cle} : rejoué deux fois de suite, chaque parcours rend les mêmes réponses ({r.get('comptes')}, {r.get('duree')} s)",
                "erreur" not in r and not r["instables"], r.get("erreur") or r["instables"][:5])
    elif "--contre" in argv:
        contre(os.path.abspath(options["--contre"]), [c for c in voulus if os.path.exists(P.fichier(c))], int(options.get("--max") or 3))
    elif choisis or "--tout" in argv:
        for cle, r in lancer("controler", [c for c in voulus if os.path.exists(P.fichier(c))]).items():
            verdict(cle, r)
    else:
        ensemble(cles)
        mutations(charger(RACINE))
    return fin(t0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
