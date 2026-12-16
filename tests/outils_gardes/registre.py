# -*- coding: utf-8 -*-
"""Le REGISTRE d'une garde de classe (lot DH, 16/12/2026) : les fautes que la garde trouve sur le code de 38a8e33, une
entrée par faute, et qui ne peut que RÉTRÉCIR.

Une entrée : {"cle": identité stable de la faute, "n": combien de fois elle se lit, "retiree_par": la correction du plan
qui la retirera (« K4.1 », « K7.1 »…) ou « en attente de Qn » (une question au propriétaire), puis ce qu'il faut pour la
lire (module, cas, texte…)}. La garde compare ce qu'elle trouve au registre, clé par clé :

- une clé trouvée et absente du registre, ou trouvée plus souvent que son « n » : une FAUTE NOUVELLE — rouge ;
- une clé du registre trouvée moins souvent que son « n » (ou plus du tout) : une entrée qui NE SE REPRODUIT PLUS —
  rouge aussi, jusqu'à ce que le registre la retire (``outils/registres_gardes.py --retirer <garde>``) : le registre
  dit toujours exactement ce qui reste ;
- le registre ne GRANDIT jamais : chaque clé (et son « n ») doit être dans le registre tel que le commit qui l'a CRÉÉ
  l'a versé (lu par git) — une entrée ajoutée à la main pour faire passer une faute nouvelle rougit ; une BORNE (l'écart
  relatif qu'une faute ne doit pas dépasser) ne monte pas non plus au-dessus de celle de la création (constat de relecture
  du 16/12/2026 : l'outil qui « ne fait que rétrécir » relevait les bornes, et une aggravation passait au vert).

Le registre est écrit la PREMIÈRE fois par l'outil hors suite (``outils/registres_gardes.py --ecrire``), jamais par une
suite ; l'outil refuse ensuite d'y ajouter quoi que ce soit."""
import json
import os
import subprocess

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOSSIER = os.path.join(RACINE, "tests", "donnees", "registres")


def chemin(nom: str) -> str:
    return os.path.join(DOSSIER, f"{nom}.json")


def lire(nom: str):
    """Le registre ``nom`` (dict), ou None s'il n'existe pas."""
    try:
        with open(chemin(nom), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def comptes(reg) -> dict:
    """{clé: n} d'un registre (vide s'il manque)."""
    return {e["cle"]: int(e.get("n", 1)) for e in (reg or {}).get("entrees", [])}


def comparer(trouve: dict, reg) -> tuple:
    """(nouvelles, disparues) : [(clé, n trouvé, n du registre)] — une faute nouvelle (absente ou plus fréquente), une
    entrée qui ne se reproduit plus (moins fréquente ou absente)."""
    attendu = comptes(reg)
    nouvelles = sorted((k, n, attendu.get(k, 0)) for k, n in trouve.items() if n > attendu.get(k, 0))
    disparues = sorted((k, trouve.get(k, 0), n) for k, n in attendu.items() if trouve.get(k, 0) < n)
    return nouvelles, disparues


def a_la_creation(nom: str):
    """Le registre tel que le commit qui l'a CRÉÉ l'a versé (git), ou None (pas de dépôt git, fichier pas encore
    versé)."""
    rel = os.path.relpath(chemin(nom), RACINE).replace(os.sep, "/")
    try:
        p = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", rel], cwd=RACINE,
                           capture_output=True, text=True, timeout=30)
        h = [l for l in p.stdout.split() if l.strip()]
        if p.returncode != 0 or not h:
            return None
        # (le commit le plus RÉCENT qui l'a ajouté : un registre retiré puis recréé exprès repart de sa recréation)
        q = subprocess.run(["git", "show", f"{h[0]}:{rel}"], cwd=RACINE, capture_output=True, text=True, timeout=30)
        return json.loads(q.stdout) if q.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


TOL_BORNE = 1e-9


def bornes(reg) -> dict:
    """{clé: borne} des entrées qui en portent une."""
    return {e["cle"]: e["borne"] for e in (reg or {}).get("entrees", []) if e.get("borne") is not None}


def croissances(reg, orig) -> list:
    """Ce qui a GRANDI de ``orig`` (le registre de la création) à ``reg`` : une clé absente, un « n » plus grand, une borne
    plus haute. [chaîne lisible]."""
    o, ob = comptes(orig), bornes(orig)
    out = [k for k, n in comptes(reg).items() if n > o.get(k, 0)]
    out += [f"{k} : borne {b:.6e} > {ob[k]:.6e} à la création" for k, b in bornes(reg).items()
            if k in ob and b > ob[k] * (1 + TOL_BORNE) + 1e-15]
    return sorted(out)


def grandit(nom: str) -> list:
    """Les clés du registre d'aujourd'hui qui n'étaient pas dans le registre à sa création (ou avec un « n » plus grand,
    ou une borne plus haute) : le registre a GRANDI. [] si la création n'est pas lisible (le contrôle le dit à part)."""
    reg, orig = lire(nom), a_la_creation(nom)
    if reg is None or orig is None:
        return []
    return croissances(reg, orig)


def retirer(existant: dict, trouve: dict) -> tuple:
    """La fusion de ``--retirer`` (outils/registres_gardes.py), une fonction pure : chaque entrée existante gardée avec
    son « n » ramené à ce qui se reproduit, sa BORNE ramenée au plus petit de l'ancienne et de celle du jour ; rien de
    nouveau. Rend (entrées gardées, retirées, REFUSÉES) — refusée : une faute nouvelle, plus fréquente, ou AGGRAVÉE (sa
    borne du jour dépasse celle du registre) ; l'outil n'écrit rien quand il y en a une."""
    gardees, retirees, refusees = [], [], []
    connus = {e["cle"]: e for e in existant.get("entrees", [])}
    for e in existant.get("entrees", []):
        t = trouve.get(e["cle"])
        n = min(e.get("n", 1), t["n"]) if t else 0
        if n <= 0:
            retirees.append(e["cle"])
            continue
        if n < e.get("n", 1):
            retirees.append(f"{e['cle']} : {e.get('n', 1)} → {n}")
        e2 = dict(t, n=n)
        if e.get("borne") is not None:
            b = t.get("borne")
            if b is not None and b > e["borne"] * (1 + TOL_BORNE) + 1e-15:
                refusees.append(f"{e['cle']} : AGGRAVÉE, borne {b:.6e} > {e['borne']:.6e}")
            e2["borne"] = e["borne"] if b is None else min(e["borne"], b)
        gardees.append(e2)
    refusees += [k for k, t in trouve.items() if k not in connus or t["n"] > connus[k].get("n", 1)]
    return gardees, retirees, refusees


def _ligne(e: dict) -> str:
    """Une entrée sur une ligne ; ses listes de détails (« occurrences », « lieux ») une ligne par élément."""
    simples = {k: v for k, v in e.items() if not (isinstance(v, list) and v and isinstance(v[0], dict))}
    tete = json.dumps(simples, ensure_ascii=False)
    listes = [(k, v) for k, v in e.items() if k not in simples]
    if not listes:
        return tete
    morceaux = [tete[:-1]]
    for k, v in listes:
        morceaux.append(f', {json.dumps(k)}: [\n     ' + ",\n     ".join(json.dumps(x, ensure_ascii=False) for x in v) + "]")
    return "".join(morceaux) + "}"


def ecrire(nom: str, entete: dict, entrees: list) -> str:
    """Écrit le registre (outil hors suite seulement) : l'en-tête, puis une entrée par ligne, triées par clé."""
    os.makedirs(DOSSIER, exist_ok=True)
    entrees = sorted(entrees, key=lambda e: e["cle"])
    lignes = [_ligne(e) for e in entrees]
    tete = {k: v for k, v in entete.items() if k != "entrees"}
    corps = json.dumps(tete, ensure_ascii=False, indent=1)[:-2]
    texte = corps + ',\n "entrees": [\n  ' + ",\n  ".join(lignes) + "\n ]\n}\n" if lignes else corps + ',\n "entrees": []\n}\n'
    with open(chemin(nom), "w", encoding="utf-8") as f:
        f.write(texte)
    json.loads(texte)                                   # (relu : un registre illisible ne part pas)
    return chemin(nom)


def controler(chk, nom: str, trouve: dict, decrire=None, perimetre=None) -> None:
    """Les trois contrôles d'une garde contre son registre, nommés par ``chk(nom, condition, info)`` : aucune faute
    nouvelle, aucune entrée qui ne se reproduit plus, un registre qui n'a pas grandi depuis sa création.
    ``perimetre`` (clé → bool) : une passe RESTREINTE (quelques modules) ne juge que les entrées de son périmètre — elle
    le dit ; la passe entière (sans périmètre) juge tout."""
    reg = lire(nom)
    chk(f"registre {nom}.json : présent (écrit par outils/registres_gardes.py --ecrire)", reg is not None, chemin(nom))
    if perimetre is not None and reg is not None:
        dedans = [e for e in reg.get("entrees", []) if perimetre(e["cle"])]
        print(f"     (passe RESTREINTE : {len(dedans)} entrée(s) du registre sur {len(reg.get('entrees', []))} dans son périmètre ; "
              "les autres ne sont pas jugées)")
        reg = dict(reg, entrees=dedans)
        trouve = {k: n for k, n in trouve.items() if perimetre(k)}
    nouvelles, disparues = comparer(trouve, reg)
    d = decrire or (lambda k: k)
    chk(f"{nom} : aucune faute NOUVELLE (absente du registre, ou plus fréquente) — {len(nouvelles)} trouvée(s)",
        not nouvelles, "\n".join(f"{d(k)}  ×{n} (registre : {r})" for k, n, r in nouvelles[:60]))
    chk(f"{nom} : chaque entrée du registre se reproduit encore — sinon la retirer "
        f"(outils/registres_gardes.py --retirer {nom}) — {len(disparues)} à retirer",
        not disparues, "\n".join(f"{d(k)}  ×{n} (registre : {r})" for k, n, r in disparues[:60]))
    if reg is not None:
        orig = a_la_creation(nom)
        if orig is None:
            print(f"     (registre {nom}.json pas encore versé : le contrôle « il ne grandit pas » attend son commit)")
        else:
            g = grandit(nom)
            chk(f"{nom} : le registre n'a pas grandi depuis sa création (git) — {len(g)} entrée(s) en trop",
                not g, "\n".join(g[:40]))
