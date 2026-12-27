# -*- coding: utf-8 -*-
"""Le TÉMOIN D'IDENTITÉ (étape 2 de la migration, 27/12/2026 ; docs/TESTS.md, « Le témoin d'identité ») : des PARCOURS —
des suites de requêtes du routeur, comme l'écran les envoie — et l'EMPREINTE de chaque réponse, posés sur une version
de référence. Rejoués sur une autre version, ils disent si l'écran, l'état, les fichiers et les notes PDF y sont LES MÊMES.

UN PARCOURS (``tests/identite/<clé>.json``, un par ligne) : {"sorte", "depart", "pas", "h", "lu"}
- « cas »      : un cas de ``tests/reference_refonte/cas.py`` (``depart`` : son nom), ses requêtes telles quelles ;
- « balayage » : UN geste depuis l'état final de ce cas — chaque pas repart du départ ; un pas ``["n"]`` (la note PDF)
                 lit l'état que le pas précédent a rendu ;
- « marche »   : des gestes À LA SUITE, tirés au sort (graine écrite) parmi ceux que chaque écran offre.
``h`` : l'empreinte de chaque réponse, ENTIÈRE (fragments HTML, dessins, état, résumé, message, fichier) — la trace d'une
erreur ôtée, un fichier binaire lu (une note PDF : le texte et les pixels de chaque page ; un classeur : ses membres).
``lu`` : l'empreinte de ce que L'ŒIL LIT au fil du parcours (``outils_gardes.rejeu.lus`` et ``options``) : quand ``h``
diffère et ``lu`` non, seuls le balisage, un dessin ou l'état ont bougé.

UN PAS (``requete`` le traduit) :
    ["m", "a/0/b", valeur]   modifier          ["e", action(, index)]  activer, ajouter, dupliquer, supprimer
    ["s", rôle]              sélecteur         ["c", rôle, nom]        choisir
    ["t", quoi]              télécharger       ["n"]                   la note PDF
    ["x", vers]              transmettre       ["b"(, rubrique)]       la bibliothèque de la note
    ["q", {requête}]         telle quelle (un cas de référence)
    ["k"(, clé, valeur | {clés})]  consulter une rubrique de bibliothèque (``depart`` : « beton/ancrages »)
    ["g"(, "a/b", valeur)]   la page « Paramètres » d'un module (``depart`` : sa clé) ; ["ng"] une note neuve à ce gabarit

Les parcours sont ÉCRITS une fois (``explorer``, qui lit les gestes de chaque écran : ``gestes.py``) puis STOCKÉS : les
rejouer ne relit aucun écran. Ce module ne charge RIEN du dépôt lui-même : il reçoit ``RJ`` (``outils_gardes.rejeu``),
celui de l'arbre qu'on rejoue — ``tests/test_identite.py --contre <autre arbre>`` rejoue ainsi une autre version."""
import base64
import collections
import copy
import hashlib
import importlib
import io
import json
import os
import random
import zipfile

from identite import gestes as G

ICI = os.path.dirname(os.path.abspath(__file__))
GRAINE = "identité 1"
INFOS = {"nom": "Témoin", "chantier": "Identité", "indice": "A", "date": "27/12/2026"}
PSEUDO = ("bibliotheques", "gabarits")           # deux « modules » qui n'en sont pas : les bibliothèques, la page Paramètres
LONGUEUR = 20                                    # les pas d'une marche
# (gestes, notes) par module : 2 500 gestes et 400 notes, moins là où une requête ou une note coûte cher (mesuré le
# 27/12/2026 : 270 ms la requête de la cornière et du SAF, 0,8 s la note des grues, du garde-corps, du SAF)
BUDGET = {"corniere": (1300, 300), "saf": (1300, 250), "assemblages": (2500, 500), "fondation_grue": (2000, 250),
          "garde_corps": (2000, 250), "bibliotheques": (8000, 0), "gabarits": (1200, 0)}
BUDGET_DEFAUT = (2500, 400)
# ce qu'un balayage prend d'abord : plus le poids est petit, plus tôt (un refus du moteur est rare, il passe après)
POIDS = {"mini": 1, "maxi": 1, "vide": 1, "tableau": 1, "hors": 2, "texte": 2}


def est_note(pas: list) -> bool:
    """Ce pas demande une note PDF (celle d'un module, ou celle de l'éditeur de section d'une bibliothèque)."""
    return pas[0] == "n" or (pas[0] == "k" and len(pas) == 2 and isinstance(pas[1], dict) and pas[1].get("quoi") == "note_pdf")


def fichier(cle: str) -> str:
    return os.path.join(ICI, f"{cle}.json")


def _h(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]


# ====================================================================== l'empreinte d'une réponse
def binaire(octets: bytes, detail: bool = False):
    """Un fichier binaire tel qu'on le compare : une note PDF par le texte et les PIXELS (100 points par pouce) de chaque
    page — ce que l'œil voit, quoi que le fichier range autrement ; une archive (un classeur) par ses membres."""
    if octets[:5] == b"%PDF-":
        import pymupdf  # noqa: E402 — la lecture d'un PDF par une suite (permis : pymupdf)
        with pymupdf.open(stream=octets, filetype="pdf") as doc:
            return {"pdf": [{"pixels": hashlib.sha256(p.get_pixmap(dpi=100).samples).hexdigest()[:12],
                             "texte": p.get_text() if detail else _h(p.get_text())} for p in doc]}
    if octets[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(octets)) as z:
            return {"zip": [[i.filename, i.file_size, f"{i.CRC:08x}"] for i in z.infolist()]}
    return {"octets": len(octets), "sha": hashlib.sha256(octets).hexdigest()[:12]}


def canon(rep, detail: bool = False):
    """La réponse telle qu'elle est comparée : sans la trace d'une erreur (des chemins, des numéros de ligne), un fichier
    binaire — où qu'il soit — remplacé par ce qu'on y lit."""
    if isinstance(rep, dict):
        return {k: (binaire(base64.b64decode(v), detail) if k == "base64" and isinstance(v, str) else canon(v, detail))
                for k, v in rep.items() if k != "trace"}
    return [canon(v, detail) for v in rep] if isinstance(rep, list) else rep


def _note(c: dict):
    """Les pages de la note PDF qu'une réponse canonique porte — ``fichier`` (un module), ``editeur.fichier`` (l'éditeur de
    section d'une bibliothèque) —, ou None."""
    ed = c.get("editeur")
    for f in (c.get("fichier"), ed.get("fichier") if isinstance(ed, dict) else None):
        if isinstance(f, dict) and isinstance(f.get("base64"), dict) and "pdf" in f["base64"]:
            return f["base64"]["pdf"]
    return None


def empreinte(rep: dict) -> str:
    """Dix chiffres. D'une NOTE PDF, les cinq premiers disent ce qui s'y LIT, les cinq suivants tout le reste."""
    c = canon(rep)
    pages = _note(c)
    return _h([p["texte"] for p in pages])[:5] + _h(c)[:5] if pages else _h(c)


def lecture(RJ, rep: dict) -> list:
    """Ce que l'œil lit d'une réponse, dans l'ordre : [(surface, texte)] — écran, champ, infobulle, message, option."""
    return [[s, t] for _ch, s, t in RJ.lus(rep) + RJ.options(rep)]


# ====================================================================== une séance : ce qui passe d'une requête à l'autre
def requete(pas: list) -> dict:
    """La requête du routeur qu'un pas décrit (sans le module ni l'état, que la séance pose)."""
    k, a = pas[0], pas[1:]
    if k == "m":
        return {"action": "modifier", "chemin": a[0].split("/"), "valeur": a[1]}
    if k == "e":
        return {"action": a[0], **({"index": a[1]} if len(a) > 1 else {})}
    if k == "s":
        return {"action": "selecteur", "role": a[0]}
    if k == "c":
        return {"action": "choisir", "role": a[0], "nom": a[1]}
    if k in ("t", "n"):
        return {"action": "telecharger", "quoi": a[0] if k == "t" else "note_pdf", "infos": dict(INFOS)}
    if k == "x":
        return {"action": "transmettre", "vers": a[0], "date": INFOS["date"]}
    if k == "b":
        return {"action": "bibliotheque", "rubrique": a[0] if a else None, "params": {}}
    if k == "q":
        return copy.deepcopy(a[0])
    raise ValueError(f"pas inconnu : {pas!r}")


class Seance:
    """L'état d'une note et son carnet, les paramètres d'une rubrique de bibliothèque, ou le gabarit d'un module sur la
    page « Paramètres » — gardés d'une requête à la suivante, comme la page les garde."""

    def __init__(self, RJ, cle: str, depart=None):
        self.RJ, self.cle, self.depart = RJ, cle, depart
        self.revenir()

    def revenir(self):
        """Au départ : l'état et le carnet du cas (une note) ; aucun gabarit ; d'une bibliothèque, aucun paramètre — ou
        ceux que le moteur rend à l'ouverture du départ (« autres/sections {"agir": …} » : un exemple ouvert)."""
        self.etat, self.carnet = copy.deepcopy(self.depart or (None, None)) if self.cle not in PSEUDO else ({}, None)
        if self.cle == "bibliotheques" and " " in self.depart:
            if not hasattr(self, "_ouvert"):
                self._ouvert = self._consulter(["k", json.loads(self.depart.split(" ", 1)[1])]).get("params") or {}
            self.etat = copy.deepcopy(self._ouvert)

    def envoyer(self, pas: list) -> dict:
        if self.cle == "bibliotheques":
            return self._consulter(pas)
        if self.cle == "gabarits":
            return self._gabarit(pas)
        q = requete(pas)
        if "etat" not in q and q.get("action") != "nouveau" and self.etat is not None:
            q["etat"] = copy.deepcopy(self.etat)
        if self.carnet is not None and "carnet" not in q:
            q["carnet"] = copy.deepcopy(self.carnet)
        rep = self.RJ.req(self.cle, q)
        if rep.get("ok") and isinstance(rep.get("etat"), dict):
            self.etat = rep["etat"]
        if isinstance(rep.get("carnet"), list):
            self.carnet = rep["carnet"]
        return rep

    def _consulter(self, pas):
        bib, rubrique = self.depart.split(" ", 1)[0].split("/")
        params = dict(self.etat)
        if len(pas) == 3:
            params[pas[1]] = pas[2]
        elif len(pas) == 2:
            params.update(pas[1])
        rep = self.RJ.req(None, {"action": "consulter", "bibliotheque": bib, "rubrique": rubrique, "params": params})
        if rep.get("ok") and isinstance(rep.get("params"), dict):
            self.etat = rep["params"]                     # (les paramètres relus par le moteur : js/biblio.js les garde)
        return rep

    def _gabarit(self, pas):
        if pas[0] == "ng":
            return self.RJ.req(self.depart, {"action": "nouveau", "gabarit": copy.deepcopy(self.etat)})
        q = {"action": "gabarit", "gabarit": copy.deepcopy(self.etat)}
        if len(pas) == 3:
            q.update(chemin=pas[1].split("/"), valeur=pas[2])
        rep = self.RJ.req(self.depart, q)
        if len(pas) == 3 and rep.get("ok") and not rep.get("message"):
            self.etat = rep.get("ecarts") or {}           # (une saisie refusée ne change pas le gabarit : ecran_parametres.js)
        return rep


_DEPARTS = {}


def depart_de(RJ, cle: str, nom: str):
    """(état, carnet) à la fin du cas de référence ``nom`` (None s'il finit sur une erreur) — une fois par processus."""
    if (cle, nom) not in _DEPARTS:
        seance, rep = Seance(RJ, cle), None
        for _i, _pas, rep in jouer(RJ, cle, {"sorte": "cas", "depart": nom}, seance):
            pass
        _DEPARTS[(cle, nom)] = (seance.etat, seance.carnet) if rep is not None and rep.get("ok") and seance.etat is not None else None
    return _DEPARTS[(cle, nom)]


def jouer(RJ, cle: str, p: dict, seance=None):
    """Rejoue un parcours : rend (rang du pas, pas, réponse) à chaque pas."""
    if p["sorte"] == "cas":
        case = next(c for c in RJ.cas_reference().CAS[cle] if c["nom"] == p["depart"])
        seance, pas = seance or Seance(RJ, cle), [["q", q] for q in case["pas"]]
    else:
        seance = Seance(RJ, cle, p["depart"] if cle in PSEUDO else depart_de(RJ, cle, p["depart"]))
        pas = p["pas"]
    for i, un in enumerate(pas):
        if p["sorte"] == "balayage" and un[0] not in ("n", "ng"):
            seance.revenir()
        rep = seance.envoyer(un)
        yield i, un, rep
        if p["sorte"] == "cas" and not rep.get("ok"):     # (comme ``rejeu.rejouer`` : un cas s'arrête à sa première erreur)
            return


def photographier(RJ, cle: str, p: dict, lu: bool = True) -> dict:
    """Les empreintes d'un parcours rejoué : {"h": [une par pas], "lu": celle de ce qui s'y lit (si ``lu``)}."""
    h, vu = [], hashlib.sha256()
    for _i, _pas, rep in jouer(RJ, cle, p):
        h.append(empreinte(rep))
        if lu:
            vu.update(json.dumps(lecture(RJ, rep), ensure_ascii=False).encode("utf-8"))
    return {"h": h, **({"lu": vu.hexdigest()[:10]} if lu else {})}


# ====================================================================== l'explorateur : écrire les parcours
def _candidats(RJ, seance, base, rng) -> list:
    """[(classe, poids, pas)] : chaque requête que l'écran ``base`` offre. ``classe`` : (genre, gabarit du chemin, étiquette) —
    les options d'un menu, les noms d'un sélecteur, les lignes d'un tableau n'en font qu'une, et l'ordre DANS une classe
    est tiré au sort (les premiers pris ne sont pas les premiers de la liste)."""
    out = []
    for c in G.controles(base):
        ou = G.gabarit(str(c["ou"]))
        for etiquette, pas in G.requetes(c):
            classe = "option" if etiquette.startswith("option ") else etiquette
            out.append(((c["genre"], ou, classe), POIDS.get(classe, 0), pas))
        if c["genre"] == "selecteur":
            rep = seance.envoyer(["s", c["ou"]])
            noms = [x["ou"] for x in G.controles(rep) if x["genre"] == "choix"] if rep.get("ok") else []
            out.extend((("selecteur", ou, "nom"), 0, ["c", c["ou"], nom]) for nom in noms)
    places = collections.defaultdict(list)
    for i, (classe, _poids, _pas) in enumerate(out):
        places[classe].append(i)
    for ici in places.values():
        meles = [out[i] for i in ici]
        rng.shuffle(meles)
        for i, x in zip(ici, meles):
            out[i] = x
    return out


def _ecran(rep) -> bool:
    return bool(rep.get("ok")) and any(k in rep for k in ("donnees", "resultat", "html", "tableau"))


def _marche(RJ, cle, depart, d, rng, avec_note) -> dict:
    """Une marche : ``LONGUEUR`` gestes tirés au sort, chacun parmi ceux que l'écran du moment offre."""
    seance = Seance(RJ, cle, d)
    ouvrir = ["k"] if cle == "bibliotheques" else ["g"] if cle == "gabarits" else ["q", {"action": "calculer"}]
    ecran, pas = seance.envoyer(ouvrir), []
    while len(pas) < LONGUEUR and _ecran(ecran):
        sacs = collections.defaultdict(list)
        for c in G.controles(ecran):
            sac = ("saisie" if c["genre"] in ("nombre", "entier", "texte", "zone", "coller") else
                   "choix" if c["genre"] in ("menu", "segment", "case", "sel") else
                   "structure" if c["genre"] in ("element", "selecteur", "agir") else None)
            if sac and G.requetes(c):
                sacs[sac].append(c)
        if not sacs:
            break
        noms = sorted(sacs)
        c = rng.choice(sacs[rng.choices(noms, weights=[{"saisie": 5, "choix": 3, "structure": 2}[n] for n in noms])[0]])
        liste = G.requetes(c)
        # (d'un champ numérique : « un peu moins », « un peu plus » sept fois sur dix, sinon une borne ou un refus)
        un = rng.choice(liste[:2] if c["genre"] in ("nombre", "entier") and rng.random() < 0.7 else liste)[1]
        rep = seance.envoyer(un)
        pas.append(un)
        if c["genre"] == "selecteur" and rep.get("ok"):
            noms_s = [x["ou"] for x in G.controles(rep) if x["genre"] == "choix"]
            if noms_s:
                un = ["c", c["ou"], rng.choice(noms_s)]
                rep = seance.envoyer(un)
                pas.append(un)
        # (l'écran d'après : une réponse entière — pas une erreur, un fichier, ni les seules complétions de l'éditeur)
        if _ecran(rep) and ("resume" in rep or cle in PSEUDO) and not (rep.get("editeur") or {}).get("seul"):
            ecran = rep
    if cle == "gabarits":
        pas.append(["ng"])
    pas += [un for c in G.controles(ecran) if c["genre"] == "note" for _nom, un in G.requetes(c)]   # (la note de l'éditeur de section)
    return {"sorte": "marche", "depart": depart, "pas": pas + ([["n"]] if avec_note else [])}


def explorer(RJ, cle: str, n_gestes: int = None, n_notes: int = None, graine: str = GRAINE) -> list:
    """Les parcours d'un module (ou des bibliothèques, ou des gabarits), SANS leurs empreintes : chaque cas de référence,
    un balayage par départ (six dixièmes des gestes : chaque champ, chaque choix de chaque écran d'abord UNE fois — tous,
    même au-delà du compte —, puis leurs autres saisies et leurs redites depuis d'autres départs), des marches (le
    reste), et les notes PDF réparties (les départs, la fin des marches, puis un geste du balayage sur k)."""
    n_gestes, n_notes = (BUDGET.get(cle, BUDGET_DEFAUT)[0] if n_gestes is None else n_gestes,
                         BUDGET.get(cle, BUDGET_DEFAUT)[1] if n_notes is None else n_notes)
    parcours = []
    if cle == "bibliotheques":
        from api_web import routeur                       # (l'explorateur seul : les rubriques de chaque bibliothèque)
        from api_web import biblio_sections
        departs = [f"{b}/{r}" for b, m in routeur.BIBLIOTHEQUES.items() for r in importlib.import_module(m).CLES]
        departs += ["autres/sections " + json.dumps({"agir": {"type": "exemple", "cle": k}}) for k, _nom in biblio_sections.EXEMPLES]
        departs = [(d, d) for d in departs]
        ouvrir = ["k"]
    elif cle == "gabarits":
        from api_web import gabarit, registre
        departs = [(k, k) for k in registre.cles() if gabarit.a_un_gabarit(registre.module(k))]
        ouvrir = ["g"]
    else:
        cas = RJ.cas_reference().CAS.get(cle, [])
        parcours = [{"sorte": "cas", "depart": c["nom"]} for c in cas]
        departs = [(c["nom"], depart_de(RJ, cle, c["nom"])) for c in cas]
        departs = [(nom, d) for nom, d in departs if d is not None]
        ouvrir = ["q", {"action": "calculer"}]
        n_notes = n_notes if cle in RJ.notes_pdf() else 0
    if not departs:
        return parcours
    # ---- le balayage : (rang de la redite + poids, départ, place)
    rangs, candidats, biblio = collections.Counter(), [], {}
    for i_d, (nom, d) in enumerate(departs):
        seance = Seance(RJ, cle, d)
        base = seance.envoyer(ouvrir)
        if not _ecran(base):
            continue
        if cle not in PSEUDO:                             # la bibliothèque DE LA NOTE : chacune de ses rubriques
            from api_web import routeur
            b = seance.envoyer(["b"]).get("bibliotheque")
            biblio[i_d] = [["b"]] + [["b", r] for r in (importlib.import_module(routeur.BIBLIOTHEQUES[b]).CLES if b in routeur.BIBLIOTHEQUES else ())]
        for classe, poids, pas in _candidats(RJ, seance, base, random.Random(f"{graine}|{cle}|{nom}")):
            candidats.append((rangs[classe] + poids, i_d, len(candidats), pas, classe[:2]))
            rangs[classe] += 1
    ordre, vus, premiers, autres = sorted(candidats, key=lambda c: c[:3]), set(), [], []
    for c in ordre:
        (autres if c[4] in vus else premiers).append(c)
        vus.add(c[4])
    pris = sorted(premiers + autres[:max(0, (6 * n_gestes) // 10 - len(premiers))], key=lambda c: (c[1], c[2]))
    n_marches = max(1, (n_gestes - len(pris)) // LONGUEUR)
    # ---- les notes : chaque départ, chaque fin de marche, puis un geste sur k au fil des balayages
    reste = max(0, n_notes - len(departs) - n_marches)
    k_note, vu = (max(1, sum(1 for c in pris if c[3][0] in "mce") // reste) if reste else 0), 0
    for i_d, (nom, _d) in enumerate(departs):
        pas = ([["n"]] if n_notes else [ouvrir] if cle in PSEUDO else []) + biblio.get(i_d, [])
        for c in pris:
            if c[1] != i_d:
                continue
            pas.append(c[3])
            if cle == "gabarits":
                pas.append(["ng"])                        # (la note neuve que ce gabarit donne)
            elif k_note and c[3][0] in "mce":
                vu += 1
                if vu % k_note == 0:
                    pas.append(["n"])
        if pas:
            parcours.append({"sorte": "balayage", "depart": nom, "pas": pas})
    for w in range(n_marches):
        nom, d = departs[w % len(departs)]
        parcours.append(_marche(RJ, cle, nom, d, random.Random(f"{graine}|{cle}|marche {w}"), bool(n_notes)))
    return parcours


def _adresse(un: list):
    """Ce qu'un pas TOUCHE (le gabarit d'un chemin, un paramètre, un rôle), ou None."""
    if un[0] in ("m", "k", "g", "c", "s") and len(un) > 1:
        return "+".join(sorted(un[1])) if isinstance(un[1], dict) else G.gabarit(str(un[1]))
    return None


def non_touches(RJ, cle: str, parcours: list) -> list:
    """Les champs et les choix des écrans de départ qu'AUCUN pas stocké ne touche (un champ né depuis le dernier gel) :
    « genre · gabarit du chemin », triés."""
    touches = {_adresse(un) for p in parcours for un in p.get("pas", [])}
    if cle in PSEUDO:
        departs = [(nom, nom) for nom in sorted({p["depart"] for p in parcours})]
        ouvrir = ["k"] if cle == "bibliotheques" else ["g"]
    else:
        departs = [(c["nom"], depart_de(RJ, cle, c["nom"])) for c in RJ.cas_reference().CAS.get(cle, [])]
        ouvrir = ["q", {"action": "calculer"}]
    manque = set()
    for _nom, d in departs:
        if d is None:
            continue
        for c in G.controles(Seance(RJ, cle, d).envoyer(ouvrir)):
            if (c["genre"] in ("nombre", "entier", "texte", "zone", "menu", "segment", "case", "sel", "selecteur") and G.requetes(c)
                    and G.gabarit(str(c["ou"])) not in touches):
                manque.add(f"{c['genre']} · {G.gabarit(str(c['ou']))}")
    return sorted(manque)


# ====================================================================== le fichier
def lire(cle: str) -> dict:
    with open(fichier(cle), encoding="utf-8") as f:
        return json.load(f)


def ecrire(cle: str, tete: dict, parcours: list) -> None:
    """Le fichier du module : l'en-tête, puis UN PARCOURS PAR LIGNE (un regel ne réécrit que les lignes qui changent)."""
    with open(fichier(cle), "w", encoding="utf-8") as f:
        f.write("{" + ",\n ".join(f"{json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}" for k, v in tete.items()))
        f.write(',\n "parcours": [\n  ' + ",\n  ".join(json.dumps(p, ensure_ascii=False, separators=(",", ":")) for p in parcours) + "\n ]}\n")
