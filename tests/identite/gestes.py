# -*- coding: utf-8 -*-
"""Les GESTES qu'un écran offre (témoin d'identité, étape 2 de la migration, 27/12/2026) : lus dans une réponse du routeur
comme la page les lit — ``site/web/js/etabli.js`` et ``commun.js`` (valeurSaisie, segmentAEnvoyer) pour une note,
``biblio.js`` pour une bibliothèque (``data-param``) — sans dépendre d'une classe CSS, hors le « on » d'un segment allumé.

Ne sert qu'à POSER les parcours (``tests/test_identite.py --geler``) et à dire ce qu'ils ne touchent pas : la suite, elle,
rejoue les requêtes STOCKÉES — un écran refait ne change pas les cas déjà posés.

    controles(rep)        -> [contrôle] : {"genre", "ou" (chemin, paramètre, rôle…), "valeur", "min", "max", "options"…}
    requetes(c)           -> [(étiquette, pas)] : ce qu'on peut envoyer depuis ce contrôle (``parcours.requete`` lit un pas)
    gabarit(chemin)       -> « cas/2/charges/1/v » → « cas/#/charges/#/v » (une ligne de tableau ne compte qu'une fois)
"""
import json
import re
from html.parser import HTMLParser

HORS = ("etat", "carnet", "trace", "fichier", "params", "valeurs", "usine", "ecarts", "editeur")   # ce qui n'est pas un fragment
_SANS_FIN = {"input", "br", "img", "hr", "meta", "link", "source", "col", "wbr", "area"}
_SAISIES = ("checkbox", "file", "hidden", "range", "radio")
# ce qu'on COLLE (un tableau copié d'Excel : des tabulations, plusieurs lignes) et ce qu'on TAPE dans un champ de texte
TABLEAU = "12\t15\t18\t21\n22\t25\t28\t31"
ESSAI_COLLE = "0,5 ; 2,1 ; 30\n1,0 ; 4,5 ; 60\n1,5 ; 8,0 ; 90\n2,0 ; 12,5 ; 150"
TEXTE = "Témoin é 1"


def gabarit(chemin: str) -> str:
    return re.sub(r"/\d+(?=/|$)", "/#", chemin)


def nombre(t):
    """La valeur d'un champ numérique tel qu'il est écrit (« 1 250,5 », « −0,8 »), ou None."""
    try:
        return float(re.sub(r"\s", "", t or "").replace(",", ".").replace("−", "-"))
    except ValueError:
        return None


def ecrire(x: float, entier: bool = False) -> str:
    """Un nombre comme on le tape : la virgule, quatre chiffres significatifs au plus, jamais d'exposant."""
    if entier:
        return str(round(x))
    t = f"{x:.4g}"
    if "e" in t:
        t = f"{x:.6f}".rstrip("0").rstrip(".")
    return (t if t not in ("-0", "") else "0").replace(".", ",")


class _Ecran(HTMLParser):
    """Les contrôles d'un fragment, dans l'ordre du document."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.c, self._pile, self._menu, self._option = [], [], None, None

    def _param(self):
        return next((p for _t, p in reversed(self._pile) if p), None)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag not in _SANS_FIN:
            self._pile.append((tag, a.get("data-param") if tag not in ("select", "textarea", "button") else None))
        if tag == "option":
            if self._menu is not None:
                self._option = [a.get("value"), "selected" in a]
                if a.get("value") is not None:
                    self._poser_option("")
            return
        inerte = "disabled" in a
        ou = a.get("data-chemin") or a.get("data-param")
        sorte = "chemin" if a.get("data-chemin") else "param"
        if tag == "select" and ou:
            self._menu = {"genre": "menu", "sorte": sorte, "ou": ou, "valeur": None, "options": []}
            if not inerte:
                self.c.append(self._menu)
        elif tag == "textarea" and ou and not inerte:
            self.c.append({"genre": "zone", "sorte": sorte, "ou": ou, "coller": "data-coller" in a})
        elif tag == "input" and ou and not inerte and a.get("type") not in _SAISIES[1:]:
            if a.get("type") == "checkbox":
                self.c.append({"genre": "case", "sorte": sorte, "ou": ou, "valeur": "checked" in a})
            else:
                genre = a.get("data-sorte") if a.get("data-sorte") in ("nombre", "entier") else "texte"
                self.c.append({"genre": genre, "sorte": sorte, "ou": ou, "valeur": a.get("value") or "", "min": nombre(a.get("data-min")),
                               "max": nombre(a.get("data-max")), "vide": "data-vide" in a,
                               "chiffres": genre != "texte" or a.get("inputmode") == "decimal"})
        elif tag == "button" and "data-valeur" in a and not inerte:
            ou, sorte = (a["data-chemin"], "chemin") if a.get("data-chemin") else (a.get("data-param") or self._param(), "param")
            # (un segment allumé ne renvoie rien ; une puce à bascule part toujours : commun.segmentAEnvoyer)
            if ou and ("on" not in (a.get("class") or "").split() or "data-bascule" in a):
                self.c.append({"genre": "segment", "sorte": sorte, "ou": ou, "valeur": a["data-valeur"]})
        if tag == "input" and a.get("data-coller") and not inerte:
            self.c.append({"genre": "coller", "sorte": "chemin", "ou": a["data-coller"]})
        if a.get("data-sel"):                             # une ligne, une case d'une bibliothèque : ses paramètres
            try:
                sel = json.loads(a["data-sel"])
                if isinstance(sel, dict) and sel:
                    self.c.append({"genre": "sel", "sorte": "param", "ou": "+".join(sorted(sel)), "valeur": sel})
            except ValueError:
                pass
        if a.get("data-plan-clic"):                       # une poignée d'un dessin : {"chemin", "valeur"}
            try:
                clic = json.loads(a["data-plan-clic"])
                self.c.append({"genre": "segment", "sorte": "chemin", "ou": clic["chemin"], "valeur": clic["valeur"]})
            except (ValueError, KeyError, TypeError):
                pass
        for nom, genre in (("data-activer", "activer"), ("data-supprimer", "supprimer"), ("data-dupliquer-index", "dupliquer")):
            if (a.get(nom) or "").isdigit() and not (genre == "activer" and "on" in (a.get("class") or "").split()):
                self.c.append({"genre": "element", "ou": genre, "valeur": int(a[nom])})
        for nom in ("data-ajouter", "data-dupliquer"):
            if nom in a:
                self.c.append({"genre": "element", "ou": nom[5:], "valeur": None})
        if tag == "button" and a.get("data-pk") and not inerte:
            self.c.append({"genre": "selecteur", "ou": a["data-pk"]})
        if a.get("data-choix"):
            self.c.append({"genre": "choix", "ou": a["data-choix"]})
        for nom in ("data-telecharger", "data-ouvrage"):
            if a.get(nom):
                self.c.append({"genre": "fichier", "ou": a[nom]})
        if a.get("data-transmettre"):
            self.c.append({"genre": "transmettre", "ou": a["data-transmettre"]})

    def _poser_option(self, texte):
        valeur, choisie = self._option
        valeur = texte.strip() if valeur is None else valeur
        self._menu["options"].append(valeur)
        if choisie:
            self._menu["valeur"] = valeur
        self._option = None

    def handle_data(self, data):
        if self._option is not None:                      # une option sans « value » : son texte est sa valeur
            self._poser_option(data)

    def handle_endtag(self, tag):
        if tag == "select":
            self._menu = None
        for i in range(len(self._pile) - 1, -1, -1):
            if self._pile[i][0] == tag:
                del self._pile[i:]
                break


# L'ÉDITEUR DE SECTION (Bibliothèque Autres) : chaque geste part avec « suite » et le CADRE du dessin, comme la page
# (site/web/js/sections_editeur.js, envoyer et cadreDessin) — un PC, un téléphone ; la ligne de commande et sa complétion
CADRES = ([1180, 700, 13], [390, 627, 16])
COMMANDES = ("tube 1100 10,2", "hea 200", "ipe 300 y 50", "plat 220 12 z 101", "rond 30", "entaille 150 x3", "trou 22 20 y 89",
             "trou 30", "coupe z 50", "upn 200 y -60 z 30", "plat 220 z 101", "tube 1100")
DEBUTS = ("tu", "pl", "h", "co", "tr", "x")


def _editeur(rep) -> list:
    """Les gestes de l'éditeur de section : ce que le moteur seul sait faire — ``agir`` (api_web/biblio_sections.py : un
    exemple, une cote tapée, un choix, une pièce retournée, détachée, supprimée, une commande, une complétion) —, l'APERÇU
    d'une cote sur un brouillon (le document validé gardé), et la note PDF."""
    e = rep.get("editeur")
    if not isinstance(e, dict) or e.get("seul"):
        return []
    agir = [("exemple", {"cle": k}) for k in re.findall(r'data-sq-exemple="([^"]+)"', rep.get("tableau") or "")]
    agir += [("unite", {}), ("vider", {}), ("rho", {"valeur": "7000"}), ("rho", {"valeur": "0"})]
    agir += [("commande", {"texte": t}) for t in COMMANDES] + [("completer", {"texte": t}) for t in DEBUTS]
    apercus = []
    for c in e.get("cotes") or []:
        if c.get("editable") and isinstance(c.get("valeur"), (int, float)) and not isinstance(c.get("valeur"), bool):
            agir += [("cote", {"cle": c["cle"], "valeur": ecrire(f * c["valeur"])}) for f in (0.8, 1.3)]
            apercus.append({"type": "cote", "cle": c["cle"], "valeur": ecrire(1.1 * c["valeur"])})
        for x in c.get("choix") or []:
            if isinstance(x, dict) and "valeur" in x:
                agir.append(("choix", {"cle": c["cle"], "groupe": x.get("groupe", ""), "valeur": x["valeur"]}))
    if apercus:
        agir.append(("cote", {"cle": apercus[0]["cle"], "valeur": "abc"}))
    for o in e.get("objets") or []:
        agir += [(t, {"objet": o["objet"]}) for t in ("miroir", "detacher", "supprimer")]
        agir += [("tourner", {"objet": o["objet"], "angle": 90}), ("repeter", {"objet": o["objet"], "mode": "miroir"}),
                 ("repeter", {"objet": o["objet"], "mode": "polaire"})]
    out = [{"genre": "agir", "sorte": "param", "ou": t, "valeur": {"agir": dict(a, type=t), "suite": 1, "cadre": CADRES[i % 2]}}
           for i, (t, a) in enumerate(agir)]
    out += [{"genre": "agir", "sorte": "param", "ou": "apercu",
             "valeur": {"agir": a, "apercu": e.get("d") or "", "suite": 1, "cadre": CADRES[i % 2]}} for i, a in enumerate(apercus[:4])]
    if e.get("note_possible"):
        out.append({"genre": "note", "sorte": "param", "ou": "note_pdf"})
    return out


def controles(rep) -> list:
    """Les contrôles de l'écran qu'une réponse du routeur décrit (tous ses fragments HTML, puis l'éditeur de section),
    dans l'ordre."""
    out = []

    def visite(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k not in HORS:
                    visite(x)
        elif isinstance(v, list):
            for x in v:
                visite(x)
        elif isinstance(v, str) and "<" in v and "data-" in v:
            lecteur = _Ecran()
            lecteur.feed(v)
            out.extend(lecteur.c)
    visite(rep)
    return out + _editeur(rep)


def _nombres(c) -> list:
    """Les saisies d'un champ numérique, de la plus parlante à la plus rare : un peu moins, un peu plus, ses deux bornes,
    puis ce que le moteur doit REFUSER lui-même (hors borne, un texte)."""
    b, mi, ma, entier = nombre(c["valeur"]), c["min"], c["max"], c["genre"] == "entier"

    def borne(x):
        return min(ma if ma is not None else x, max(mi if mi is not None else x, x))
    moins, plus = (0.8 * b, 1.3 * b) if b else (1.0, 2.0)
    if entier and b:
        moins, plus = b - 1, b + 1
    out = [("moins", borne(moins)), ("plus", borne(plus)), ("mini", mi if mi is not None else 0.0),
           ("maxi", ma if ma is not None else 4.0 * (b or 1.0))]
    if ma is not None:
        out.append(("hors", ma + 1.0))
    vus, liste = {ecrire(b, entier) if b is not None else None}, []
    for nom, x in out:
        t = ecrire(x, entier)
        if t not in vus:
            vus.add(t)
            liste.append((nom, t))
    return liste + [("texte", "abc")]


def requetes(c) -> list:
    """[(étiquette, pas)] : chaque requête que ce contrôle peut envoyer (``parcours.requete`` dit ce qu'est un pas)."""
    g, ou = c["genre"], c["ou"]
    lettre = "m" if c.get("sorte") == "chemin" else "k"
    if g in ("nombre", "entier") or (g == "texte" and c["chiffres"]):
        out = _nombres(c) if g != "texte" else [(n, t) for n, t in _nombres(dict(c, genre="nombre")) if n in ("moins", "plus")]
        if c.get("vide") and c["valeur"]:
            out.append(("vide", ""))
        return [(n, [lettre, ou, t]) for n, t in out]
    if g == "texte":
        return [("texte", [lettre, ou, TEXTE])]
    if g == "zone":
        return [("texte", [lettre, ou, ESSAI_COLLE if c["coller"] else TEXTE])]
    if g == "coller":
        return [("tableau", ["m", ou, TABLEAU])]
    if g == "menu":
        return [(f"option {v}", [lettre, ou, v]) for v in c["options"] if v != c["valeur"]]
    if g == "case":
        # (une bibliothèque envoie « 1 » ou « 0 », une note un booléen : biblio.js, commun.valeurSaisie)
        return [("bascule", [lettre, ou, (not c["valeur"]) if lettre == "m" else ("0" if c["valeur"] else "1")])]
    if g == "segment":
        return [(f"valeur {c['valeur']}", [lettre, ou, c["valeur"]])]
    if g == "sel":
        return [("sel", ["k", c["valeur"]])]
    if g == "agir":
        return [("agir", ["k", c["valeur"]])]
    if g == "note":
        return [("note", ["k", {"quoi": "note_pdf", "suite": 1, "cadre": CADRES[0]}])]
    if g == "element":
        return [(ou, ["e", ou] + ([c["valeur"]] if c["valeur"] is not None else []))]
    if g == "selecteur":
        return [("ouvrir", ["s", ou])]
    if g == "fichier":
        return [("fichier", ["t", ou])]
    if g == "transmettre":
        return [("transmettre", ["x", ou])]
    return []
