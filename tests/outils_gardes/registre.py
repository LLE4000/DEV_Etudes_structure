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
- le registre ne GRANDIT jamais : chaque clé (et son « n ») ne dépasse pas LE PLUS BAS qu'elle a atteint dans le registre
  versé depuis sa (re)création (lu par git, version par version : ``au_plus_bas``) — une entrée ajoutée à la main pour
  faire passer une faute nouvelle rougit, et une entrée RETIRÉE qu'on remettrait avec sa faute aussi (constat de relecture
  du 18/12/2026 : la comparaison à la seule création laissait ré-inscrire, sans un rouge, chaque entrée que l'outil avait
  retirée) ; une BORNE (l'écart relatif qu'une faute ne doit pas dépasser) ne remonte pas non plus au-dessus de la plus
  basse versée (constat de relecture du 16/12/2026 : l'outil qui « ne fait que rétrécir » relevait les bornes, et une
  aggravation passait au vert) ;
- un registre n'est (re)créé que par les commits NOMMÉS (``RECREATIONS``) : un registre retiré puis remis ailleurs
  repartirait de zéro — toute autre création rougit.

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


# ------------------------------------------------------------------ LE PLUS BAS ATTEINT (constat de relecture du 18/12/2026)
# Les RECRÉATIONS décidées d'un fichier gardé par un cliquet (un « git rm » puis un ajout) : {chemin dans le dépôt:
# (commits)}. Sa PREMIÈRE création est toujours admise ; toute autre création qui n'est pas nommée ici rougit — un
# registre retiré puis remis repartirait de zéro. Les registres refondus au traitement de l'étape 1 du lot DH (119ef20,
# 16/12/2026 : retirés par 2357d4c, recréés sur le corpus et l'oracle du jour) ; les deux registres de P0 (décision D8 b
# du 17/12/2026 : l'identité des fautes par le texte entier — retirés par 66ad6c3, recréés par 4be1902).
_DH1 = "119ef20da5d1258134e0ab597b9e22908223070c"
_P0 = "4be19021e024b66221568299e83f502fc9a46b10"
RECREATIONS = {f"tests/donnees/registres/{n}.json": (_DH1,) for n in (
    "barre_extremes", "corpus_notes", "coupures_notes", "grilles", "point_decimal", "saisies_relues", "textes_dessins",
    "point_decimal_notes", "sans_taux_valeurs")}
RECREATIONS["tests/donnees/registres/point_decimal_notes.json"] += (_P0,)
RECREATIONS["tests/donnees/registres/sans_taux_valeurs.json"] += (_P0,)
# Les DÉMÉNAGEMENTS d'entrées : un fichier découpé emporte dans un autre une faute déjà connue — {registre: {clé
# d'aujourd'hui: clé d'origine}}. Le cliquet compte alors les deux ENSEMBLE (``d_origine``) : leur somme ne dépasse pas la
# plus basse versée. (30/12/2026, audit A4 : api_web/sol.py et api_web/soudures.py découpés par sujet.)
DEMENAGEMENTS = {"formats_lus": {"api_web/sol_mots.py · →,": "api_web/sol.py · →,",
                                 "api_web/soudures_resultat.py · →,": "api_web/soudures.py · →,"}}


def d_origine(reg, nom: str):
    """(une fonction pure) Le registre ``reg`` compté sous ses clés d'ORIGINE : une clé déménagée (``DEMENAGEMENTS``) s'ajoute
    à celle dont elle vient ; la plus haute de leurs bornes."""
    vers = DEMENAGEMENTS.get(nom)
    if not vers or reg is None:
        return reg
    n, b = {}, {}
    for e in reg.get("entrees", []):
        k = vers.get(e["cle"], e["cle"])
        n[k] = n.get(k, 0) + e.get("n", 1)
        if e.get("borne") is not None:
            b[k] = max(b.get(k, e["borne"]), e["borne"])
    return {"entrees": [dict({"cle": k, "n": v}, **({"borne": b[k]} if k in b else {})) for k, v in n.items()]}


def _git(args, timeout=60):
    """La sortie d'une commande git dans le dépôt, ou None (pas de git, erreur)."""
    try:
        p = subprocess.run(["git", *args], cwd=RACINE, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


def creations(rel: str):
    """Les commits qui ont AJOUTÉ le fichier ``rel`` (chemin dans le dépôt), du plus ancien au plus récent ; None sans
    git."""
    out = _git(["log", "--diff-filter=A", "--format=%H", "--", rel])
    return None if out is None else list(reversed(out.split()))


def creations_non_nommees(rel: str) -> list:
    """Les (re)créations du fichier ``rel`` après la première qui ne sont pas dans ``RECREATIONS`` : [commit]."""
    cr = creations(rel) or []
    return [h for h in cr[1:] if h not in RECREATIONS.get(rel, ())]


def versions(rel: str, depuis: str = None):
    """Les TEXTES du fichier ``rel`` à chaque commit qui l'a touché depuis ``depuis`` (compris ; par défaut sa dernière
    (re)création), du plus ancien au plus récent (git) : [texte] ; None : pas de git, ou pas versé."""
    if depuis is None:
        cr = creations(rel)
        if not cr:
            return None
        depuis = cr[-1]
    hs = _git(["log", "--format=%H", "--", rel])
    anc = _git(["rev-list", f"{depuis}~1"]) if _git(["rev-parse", "--verify", "--quiet", f"{depuis}~1"]) else ""
    if hs is None or anc is None:
        return None
    avant = set(anc.split())
    out = []
    for h in reversed(hs.split()):
        if h in avant:
            continue                                     # (une version d'avant la (re)création)
        t = _git(["show", f"{h}:{rel}"])
        if t is not None:
            out.append(t)
    return out


def au_plus_bas(nom: str):
    """Le registre ``nom`` ramené, clé par clé, au PLUS BAS qu'il a atteint depuis sa (re)création, version versée par
    version versée (git) : chaque « n » au plus petit (0 dès qu'une version ne porte plus la clé), chaque borne à la plus
    basse — ce que le registre d'aujourd'hui ne doit pas dépasser ; None : pas de git, pas versé."""
    rel = os.path.relpath(chemin(nom), RACINE).replace(os.sep, "/")
    vs = versions(rel)
    if not vs:
        return None
    regs = []
    for t in vs:
        try:
            regs.append(d_origine(json.loads(t), nom))
        except ValueError:
            return None
    return plus_bas(regs)


def plus_bas(regs: list) -> dict:
    """(une fonction pure) Le registre le plus bas d'une suite de registres versés : chaque clé au plus petit « n » (0 si
    une version ne la porte pas), chaque borne à la plus basse."""
    n_min, b_min = {}, {}
    for i, r in enumerate(regs):
        c, b = comptes(r), bornes(r)
        if i == 0:
            n_min, b_min = dict(c), dict(b)
            continue
        n_min = {k: min(v, c.get(k, 0)) for k, v in n_min.items()}
        b_min = {k: min(v, b[k]) if k in b else v for k, v in b_min.items()}
    return {"entrees": [dict({"cle": k, "n": v}, **({"borne": b_min[k]} if k in b_min else {})) for k, v in n_min.items()]}


TOL_BORNE = 1e-9


def bornes(reg) -> dict:
    """{clé: borne} des entrées qui en portent une."""
    return {e["cle"]: e["borne"] for e in (reg or {}).get("entrees", []) if e.get("borne") is not None}


def croissances(reg, orig) -> list:
    """Ce qui a GRANDI de ``orig`` (le registre LE PLUS BAS versé depuis la (re)création : ``au_plus_bas``) à ``reg`` :
    une clé absente, un « n » plus grand, une borne plus haute. [chaîne lisible]."""
    o, ob = comptes(orig), bornes(orig)
    out = [k for k, n in comptes(reg).items() if n > o.get(k, 0)]
    out += [f"{k} : borne {b:.6e} > {ob[k]:.6e} (la plus basse versée)" for k, b in bornes(reg).items()
            if k in ob and b > ob[k] * (1 + TOL_BORNE) + 1e-15]
    return sorted(out)


def grandit(nom: str) -> list:
    """Les clés du registre d'aujourd'hui au-dessus du PLUS BAS qu'elles ont atteint depuis la (re)création du registre
    (``au_plus_bas`` : une clé absente, retirée, un « n » plus grand, une borne plus haute) — le registre a GRANDI ; et
    chaque (re)création qui n'est pas nommée (``RECREATIONS``). [] si l'histoire n'est pas lisible (le contrôle le dit à
    part)."""
    reg, bas = d_origine(lire(nom), nom), au_plus_bas(nom)
    if reg is None or bas is None:
        return []
    rel = os.path.relpath(chemin(nom), RACINE).replace(os.sep, "/")
    return croissances(reg, bas) + [f"recréé par {h[:12]}, une recréation qui n'est pas nommée (RECREATIONS)"
                                    for h in creations_non_nommees(rel)]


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
            chk(f"{nom} : le registre n'a pas grandi — au plus le plus bas versé depuis sa (re)création, recréé seulement "
                f"par un commit nommé (git) — {len(g)} entrée(s) en trop", not g, "\n".join(g[:40]))
