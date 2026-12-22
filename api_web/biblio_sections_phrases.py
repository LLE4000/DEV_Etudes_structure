# -*- coding: utf-8 -*-
"""LES MOTS de « Section quelconque » : la PHRASE de chaque opération et le TEXTE de chaque cote, composés ICI et
nulle part ailleurs (R2) — pour l'écran (le volet Opérations, les pastilles du dessin, le titre de la saisie, les
puces, les bornes, « Lequel ? »), pour la ligne de commande (sa complétion propose la phrase entière) et pour la note
PDF (son titre, son tableau, son croquis).

Le moteur (rdm/section_*.py) CALCULE et NOMME : les valeurs viennent de ses cotes (rdm/section_cotes.cotes), de ses
liens résolus, de son tableau par opération. Ici, on CHOISIT parmi ce qui est nommé, on COMPOSE et on FORMATE (R3) :
aucun nombre n'est calculé, sauf le changement d'unité de l'affichage.

    from api_web import biblio_sections_phrases as PH
    r, m = section_libre.calculer_modele(doc)
    cotes = section_cotes.cotes(m)
    PH.lignes(m.document, r, cotes)       # [{objet, rang, numero, mots, texte, effet}, …] : le volet Opérations, la note
    PH.texte_cote(c, m.document)          # « ◠ 150 · R ext 550 », « 250 au-dessus des centres », « 95 du bas »
    PH.textes_scene(m.document, r, cotes) # {clé d'étiquette : texte} pour rdm/section_scene.scene (écran et note)

UNE PHRASE est une liste de MOTS (texte, clé de cote ou None) : « Tube Ø » · « 1 100 » (1:d) · « × » · « 10,2 » (1:t).
L'écran fait de chaque mot à clé un bouton qui ouvre la même saisie que la cote du dessin ; la note et la ligne de
commande en lisent le texte (``texte``).

Vocabulaire du bureau, sans phrase inutile : « Tube Ø 1 100 × 10,2 », « Entaille 150 arc ext. à 90° · ×3 autour du
centre », « Trou 22 × 20 à y = 89 », « Coupe · 95 du bas », « Tube Ø 40 × 3 · 250 au-dessus des centres ① ①′ » ; l'effet :
« +349,22 cm² », « −45,47 cm² », « déjà vide ». Virgule décimale, espace fine entre les milliers, moins typographique ;
longueurs en mm (ou dans l'unité du document), aires en cm², inerties en cm⁴, modules en cm³.

LE SYMBOLE D'ARC est ◠ (U+25E0) et non ⌒ (U+2312) : les polices de la note (Carlito, DejaVu Sans, celles du paquet de la
note du site) n'ont pas ⌒ ; ◠ est dans DejaVu Sans et dans les polices des systèmes. La corde garde ⌐ (U+2310).
tests/test_api_web_biblio_sections_phrases.py vérifie que chaque caractère composé ici existe dans ces polices.
"""
from typing import Dict, List, Optional, Sequence, Tuple

from rdm.section_document import SYMETRIQUES
from acier.profiles.designation import ecrite

from . import commun as C

MOINS = "−"            # le moins typographique
FINE = C.FINE               # l'espace fine insécable entre les milliers (la même que l'écran)
NBSP = C.NBSP               # l'espace insécable entre un nombre et son unité
ARC = "◠"              # ◠ : une largeur mesurée sur l'arc (voir l'en-tête)
CORDE = "⌐"            # ⌐ : une largeur mesurée sur la corde
CERCLES = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
PRIMES = ("", "′", "″", "‴", "⁗")      # ② ②′ ②″ ②‴ ②⁗ : l'original, puis ses copies
# les longueurs de l'affichage : le facteur depuis le mm et le nombre de décimales au plus (une cote « telle que tapée »)
UNITES = {"mm": (1.0, 3), "cm": (10.0, 4), "m": (1000.0, 6)}
RAYONS = {"ext": "ext.", "moy": "moy.", "int": "int."}
RAYONS_COTE = {"ext": "R ext", "moy": "R moy", "int": "R int"}
MESURES = {"arc": "arc", "corde": "corde"}
FLANCS = {"radiaux": "radiaux", "paralleles": "parallèles"}
# les bords d'une coupe dans la langue de l'atelier (rdm/section_cotes.COUPES)
COUPES = {"du_bas": "du bas", "du_haut": "du haut", "du_gauche": "du bord gauche", "du_droit": "du bord droit",
          "jusqu_au_bord": "jusqu'au bord"}
# le nom d'une forme dans une phrase, selon le rôle (« Trou » pour un outil)
NOMS = {"tube": "Tube", "rond": "Rond", "plat": "Plat", "rect": "Plat", "tube_rect": "Tube", "secteur": "Secteur",
        "contour": "Contour", "entaille": "Entaille", "demi_plan": "Coupe", "profil": "Profilé"}
# le nom d'une cote dans le titre de la saisie (« Entaille · largeur »)
NOMS_COTES = {"d": "Ø", "t": "t", "b": "b", "h": "h", "largeur": "largeur", "angle": "angle", "n": "nombre", "pas": "pas",
              "entraxe": "entraxe", "hauteur": "hauteur sur la médiatrice", "decalage": "décalage", "y": "y", "z": "z",
              "rayon": "rayon", "profil": "profilé", "r_ext": "R", "sommets": "sommets", "du_bas": "du bas", "du_haut": "du haut",
              "du_gauche": "du bord gauche", "du_droit": "du bord droit", "jusqu_au_bord": "jusqu'au bord"}
# le nom d'une accroche (rdm/section_cotes.accroches) à côté de son repère
NOMS_ACCROCHES = {"centre": "centre", "extremite": "extrémité", "milieu": "milieu", "quadrant": "quadrant",
                  "intersection": "intersection", "axe": "axe", "mediatrice": "médiatrice", "alignement": "ligne des centres",
                  "pose": "posé sur", "bord": "sur le bord", "grille": "grille"}
# les raisons d'un lien rompu ou indéfini (rdm/section_liens.py), en clair
RAISONS_LIEN = {"illisible": "lien illisible", "reference_absente": "une des deux pièces n'existe plus",
                "circulaire": "les liens se répondent en boucle", "entaille": "une entaille se place par son angle",
                "centres_confondus": "les deux centres sont confondus"}

Mot = Tuple[str, Optional[str]]


# ================================================================================================ les nombres
def nombre(x: Optional[float], nd: int = 2) -> str:
    """Un nombre de RÉSULTAT : ``nd`` décimales (l'arrondi de l'écran, api_web.commun.fr), espace fine entre les
    milliers, moins typographique ; « — » s'il manque."""
    return C.fr(x, nd).replace("-", MOINS)


def longueur(x: Optional[float], unite: str = "mm") -> str:
    """Une longueur « telle qu'on la tape » : sans zéro inutile (150, 10,2, 544,894), dans l'unité de l'affichage (le
    moteur parle en mm), espace fine entre les milliers (1 100) ; « — » si elle manque."""
    if x is None:
        return "—"
    f, dec = UNITES.get(unite, UNITES["mm"])
    v = float(x) / f
    s = C.nb(v, dec)
    if s in ("", "—"):
        return "—"
    nd = len(s.split(",")[1]) if "," in s else 0
    return nombre(v, nd)


def angle(x: Optional[float]) -> str:
    """Un angle en degrés, sans zéro inutile : « 90° », « 22,5° »."""
    return "—" if x is None else (C.nb(float(x), 3).replace("-", MOINS) + "°")


def aire(x_mm2: Optional[float], nd: int = 2) -> str:
    return nombre(None if x_mm2 is None else x_mm2 / 100.0, nd)


def inertie(x_mm4: Optional[float], nd: int = 2) -> str:
    return nombre(None if x_mm4 is None else x_mm4 / 1e4, nd)


def module(x_mm3: Optional[float], nd: int = 2) -> str:
    return nombre(None if x_mm3 is None else x_mm3 / 1e3, nd)


def masse(x: Optional[float]) -> str:
    """La masse linéique : trois décimales sous 100 kg/m (9,692), deux au-dessus (238,44) — spec § 10.1."""
    return "—" if x is None else nombre(x, 3 if abs(x) < 100.0 else 2)


def signe(x_mm2: float, nd: int = 2) -> str:
    """Une aire signée : « +349,22 cm² », « −45,47 cm² »."""
    return ("+" if x_mm2 >= 0.0 else "") + aire(x_mm2, nd) + NBSP + "cm²"


def numero(objet: int, copie: int = 0) -> str:
    """Le numéro d'un objet sur le dessin, dans le tableau et dans la note : ①, et ses copies ①′, ①″… (au-delà de la
    cinquième : ①·6)."""
    base = CERCLES[objet - 1] if isinstance(objet, int) and 1 <= objet <= len(CERCLES) else f"({objet})"
    if copie < len(PRIMES):
        return base + PRIMES[copie]
    return f"{base}·{copie + 1}"


# ================================================================================================ les phrases
def texte(mots: Sequence[Mot]) -> str:
    """Le texte d'une phrase (la note, la ligne de commande, l'infobulle)."""
    return "".join(t for t, _ in mots)


def vers_json(mots: Sequence[Mot]) -> List[Dict]:
    """Les mots d'une phrase pour la réponse de l'écran : [{texte, cle}] (une clé : le mot se touche)."""
    return [{"texte": t, "cle": k} for t, k in mots]


def _par_cle(cotes: Optional[Sequence[Dict]]) -> Dict[str, Dict]:
    return {c["cle"]: c for c in cotes or ()}


def _mot(valeur: str, cle: str, cotes: Dict[str, Dict]) -> Mot:
    """Un mot qui porte une valeur : il se touche si le moteur a nommé sa cote."""
    return (valeur, cle if cle in cotes else None)


def _val(cotes: Dict[str, Dict], cle: str, defaut=None):
    c = cotes.get(cle)
    return c["valeur"] if c is not None else defaut


def _hote(o: Dict, par_id: Dict[int, Dict]) -> Optional[Dict]:
    h = o["forme"].get("hote")
    return par_id.get(h) if isinstance(h, int) and not isinstance(h, bool) else None


def _designation(o: Dict, cotes: Dict[str, Dict], unite: str, par_id: Dict[int, Dict]) -> List[Mot]:
    """Le début d'une phrase : ce qu'est l'objet et ses dimensions."""
    f, t, i, role = o["forme"], o["forme"].get("type"), o["id"], o["role"]
    L = lambda x: longueur(x, unite)                      # noqa: E731
    k = lambda nom: f"{i}:{nom}"                           # noqa: E731
    trou = role != "plein"
    if t == "tube":
        return [(("Trou tube" if trou else "Tube") + " Ø ", None), _mot(L(f.get("d")), k("d"), cotes), (" × ", None),
                _mot(L(f.get("t")), k("t"), cotes)]
    if t == "rond":
        return [(("Trou" if trou else "Rond") + " Ø ", None), _mot(L(f.get("d")), k("d"), cotes)]
    if t in ("plat", "rect"):
        return [(("Trou" if trou else "Plat") + " ", None), _mot(L(f.get("b")), k("b"), cotes), (" × ", None),
                _mot(L(f.get("h")), k("h"), cotes)]
    if t == "tube_rect":
        return [(("Trou tube" if trou else "Tube") + " ", None), _mot(L(f.get("b")), k("b"), cotes), (" × ", None),
                _mot(L(f.get("h")), k("h"), cotes), (" × ", None), _mot(L(f.get("t")), k("t"), cotes)]
    if t == "profil":
        nom = ecrite(f["nom"]) if f.get("nom") else "Profilé"       # (K4.7) la désignation écrite ; la forme garde la clé
        return ([("Trou ", None)] if trou else []) + [_mot(nom, k("profil"), cotes)]
    if t == "secteur":
        mots = [(("Trou secteur" if trou else "Secteur") + " R ", None), _mot(L(f.get("r_ext")), k("r_ext"), cotes)]
        if f.get("r_int"):
            mots.append((f" − {L(f.get('r_int'))}", None))
        ouv = f.get("ouverture")
        if ouv is not None and float(ouv) < 360.0:
            mots.append((f", {angle(ouv)} à {angle(f.get('angle', 90.0))}", None))
        return mots
    if t == "contour":
        n = len(f.get("sommets") or [])
        arcs = sum(1 for b in (f.get("bulges") or [])[:n] if b)
        return ([(("Trou contour" if trou else "Contour") + " ", None), _mot(str(n), k("sommets"), cotes), (" sommets", None)]
                + ([(f", {arcs} arc{'s' if arcs > 1 else ''}", None)] if arcs else []))
    if t == "entaille":
        mesure = str(f.get("mesure", "arc"))
        rayon = f.get("rayon", "ext")
        mots = [("Entaille ", None), _mot(L(f.get("largeur")), k("largeur"), cotes),
                (f" {MESURES.get(mesure, mesure)} " + (RAYONS[rayon] if rayon in RAYONS else f"R {L(rayon)}"), None),
                (" à ", None), _mot(angle(f.get("angle", 90.0)), k("angle"), cotes)]
        if f.get("flancs", "radiaux") != "radiaux":
            mots.append((", flancs " + FLANCS.get(f.get("flancs"), str(f.get("flancs"))), None))
        return mots
    if t == "demi_plan":
        return _coupe(o, cotes, unite)
    return [(NOMS.get(t, str(t)), None)]


def _coupe(o: Dict, cotes: Dict[str, Dict], unite: str) -> List[Mot]:
    """« Coupe · 95 du bas », « Coupe 45° · 50 jusqu'au bord » : la cote de RÉFÉRENCE de la coupe (celle qui est écrite
    au repos, rdm/section_cotes)."""
    i = o["id"]
    ref = next((c for c in cotes.values() if c["objet"] == i and c["sorte"] == "coupe" and c["repos"]), None)
    mots: List[Mot] = [("Coupe", None)]
    oblique = ref is not None and ref["cle"].endswith(":jusqu_au_bord")
    if oblique or ref is None:
        mots += [(" ", None), _mot(angle(o["forme"].get("angle", 0.0)), f"{i}:angle", cotes)]
    if ref is not None:
        nom = ref["cle"].split(":", 1)[1]
        mots += [(" · ", None), (longueur(ref["valeur"], unite), ref["cle"]), (" " + COUPES.get(nom, nom), None)]
    return mots


def _position(o: Dict, cotes: Dict[str, Dict], unite: str) -> List[Mot]:
    """Où est l'objet, quand on l'a placé ailleurs qu'à l'origine : « à y = 89 », « à y = −150, z = 20 » ; tourné ou
    retourné ; une entaille se place par son angle (dans sa désignation), une coupe par sa cote."""
    t = o["forme"].get("type")
    if t in ("entaille", "demi_plan"):
        return []
    i = o["id"]
    mots: List[Mot] = []
    parts = []
    rep = (o.get("repeter") or {}).get("type")
    for ax in ("y", "z"):
        if rep in ("polaire",) or (rep == "miroir" and ax == "y"):
            continue                                       # (un motif se place par sa répétition)
        c = cotes.get(f"{i}:{ax}")
        if c is not None and not c["cache"]:
            parts.append((ax, c))
    for j, (ax, c) in enumerate(parts):
        mots += [(" à " if j == 0 else ", ", None), (f"{ax} = ", None), (longueur(c["valeur"], unite), c["cle"])]
    # (un tour entier ne se dit pas — « tourné de 360° » —, ni le miroir d'une forme qu'il ne change pas : un tube)
    rot = float(o.get("rot") or 0.0)
    reduit = rot % 360.0
    if min(reduit, 360.0 - reduit) > 1e-9:
        mots.append((f", tourné de {angle(rot if abs(rot) < 360.0 else reduit)}", None))
    if o.get("miroir") and t not in SYMETRIQUES:
        mots.append((", retourné", None))
    return mots


def _lien(o: Dict, liens: Dict[int, Dict], cotes: Dict[str, Dict], unite: str) -> List[Mot]:
    """« · 250 au-dessus des centres ① ①′ », et « décalage 25 » quand la symétrie est rompue."""
    li = liens.get(o["id"])
    if li is None or "pied" not in li:
        return []
    i = o["id"]
    mots: List[Mot] = [(" · ", None), (longueur(abs(li["hauteur"]), unite), f"{i}:hauteur" if f"{i}:hauteur" in cotes else None),
                       (" " + _sens_hauteur(li) + " des centres " + numero(*li["a"]) + " " + numero(*li["b"]), None)]
    c = cotes.get(f"{i}:decalage")
    if (c["repos"] if c is not None else abs(li["decalage"]) > 0.0):       # (la cote est au repos dès qu'il n'est pas nul)
        mots += [(", décalage ", None), (longueur(li["decalage"], unite), c["cle"] if c is not None else None)]
    return mots


def _sens_hauteur(li: Dict) -> str:
    """Le côté de la ligne des centres où est la pièce : la normale du lien (à gauche de a → b), du signe de la hauteur."""
    n, h = li.get("normale") or (0.0, 1.0), li["hauteur"]
    s = 1.0 if h >= 0.0 else -1.0
    ny, nz = s * n[0], s * n[1]
    if abs(nz) >= abs(ny):
        return "au-dessus" if nz > 0.0 else "au-dessous"
    return "à droite" if ny > 0.0 else "à gauche"


def _repetition(o: Dict, cotes: Dict[str, Dict], unite: str, par_id: Dict[int, Dict]) -> List[Mot]:
    """« · ×3 autour du centre », « · symétrique, entraxe 300 », « · ×4 en ligne, pas 150 »."""
    rep = o.get("repeter")
    if not rep:
        return []
    i, t = o["id"], rep.get("type")
    if t == "miroir":
        axe = rep.get("axe") or {}
        a = float(axe.get("angle", 90.0)) % 180.0
        q = axe.get("point") or (0.0, 0.0)
        if abs(a - 90.0) < 1e-9 and abs(float(q[0])) == 0.0:
            par = ""
        elif abs(a) < 1e-9 and abs(float(q[1])) == 0.0:
            par = " par rapport à y"
        else:
            par = f" par rapport à l'axe à {angle(a)} par ({longueur(q[0], unite)} ; {longueur(q[1], unite)})"
        e = cotes.get(f"{i}:entraxe")
        mots: List[Mot] = [(" · symétrique" + par, None)]
        if e is not None:
            mots += [(", entraxe ", None), (longueur(e["valeur"], unite), e["cle"])]
        return mots
    n = int(rep.get("n", 1))
    mots = [(" · ×", None), _mot(str(n), f"{i}:n", cotes)]
    if t == "polaire":
        pas = float(rep.get("pas", 0.0))
        if abs(abs(pas) * n - 360.0) > 1e-9:
            mots += [(" · pas ", None), _mot(angle(pas), f"{i}:pas", cotes)]
        c = rep.get("centre") or (0.0, 0.0)
        heberge = o["forme"].get("type") == "entaille" and _hote(o, par_id) is not None
        if heberge and float(c[0]) == 0.0 and float(c[1]) == 0.0:
            mots.append((" autour du centre", None))
        elif float(c[0]) == 0.0 and float(c[1]) == 0.0:
            mots.append((" autour de O", None))
        else:
            mots.append((f" autour de ({longueur(c[0], unite)} ; {longueur(c[1], unite)})", None))
        return mots
    p = cotes.get(f"{i}:pas")
    pas_v = rep.get("pas") or (0.0, 0.0)
    sens = "en ligne" if abs(float(pas_v[1])) <= abs(float(pas_v[0])) * 1e-12 else (
        "en colonne" if abs(float(pas_v[0])) <= abs(float(pas_v[1])) * 1e-12 else "en ligne oblique")
    mots += [(f" {sens}, pas ", None), (longueur(p["valeur"] if p else None, unite), p["cle"] if p else None)]
    return mots


def _cibles(o: Dict, doc: Dict) -> List[Mot]:
    """« · sur ① » : un outil qui ne vise pas toutes les pièces posées avant lui (sinon rien n'est dit)."""
    if o["role"] == "plein" or o.get("cibles") is None or o["forme"].get("type") == "entaille":
        return []
    avant = []
    for x in doc["objets"]:
        if x is o:
            break
        if x["role"] == "plein":
            avant.append(x["id"])
    cibles = [c for c in o["cibles"]]
    if sorted(cibles) == sorted(avant):
        return []
    if not cibles:
        return [(" · sans cible", None)]
    return [(" · sur " + ", ".join(numero(c) for c in cibles), None)]


def phrase(o: Dict, doc: Dict, cotes: Optional[Sequence[Dict]] = None, liens: Optional[Sequence[Dict]] = None) -> List[Mot]:
    """La phrase d'un objet du document (normalisé : ``modele.document``) : ce qu'il est, où il est, comment il se
    répète, ce qu'il vise. ``cotes`` (rdm/section_cotes.cotes) et ``liens`` (résultat « liens ») donnent les valeurs que
    le moteur a nommées (l'entraxe, la hauteur, la cote d'une coupe) et les clés des mots qui se touchent."""
    par_cle = _par_cle(cotes)
    par_id = {x["id"]: x for x in doc.get("objets") or []}
    unite = doc.get("unite", "mm")
    par_lien = {li["objet"]: li for li in liens or ()}
    mots = _designation(o, par_cle, unite, par_id)
    if o["id"] in par_lien and "pied" in par_lien[o["id"]]:
        mots += _lien(o, par_lien, par_cle, unite)
    else:
        mots += _position(o, par_cle, unite)
    mots += _repetition(o, par_cle, unite, par_id)
    mots += _cibles(o, doc)
    return mots


def effet(op: Optional[Dict]) -> Dict:
    """L'effet RÉEL d'une opération (une ligne de ``resultat["operations"]``, rdm/section_operations) : {code, texte} —
    code ajoute | enleve | deja_vide | hors_matiere | deja_plein | partiel ; « +349,22 cm² », « −45,47 cm² », « déjà
    vide » ; un effet partiel dit ce qui n'a pas compté (« −2,20 cm² · 2,20 hors matière ») : rien n'est compté deux fois."""
    if op is None:
        return {"code": "aucun", "texte": "—"}
    if op["effet"] == "sans_effet":
        if op["role"] == "plein":
            return {"code": "deja_plein", "texte": "déjà plein"}
        if (op.get("deja_vide") or 0.0) > 0.0:
            return {"code": "deja_vide", "texte": "déjà vide"}
        return {"code": "hors_matiere", "texte": "hors matière"}
    t = signe(op["A"])
    if op["role"] == "plein":
        if (op.get("recouvrement") or 0.0) > 0.0:
            return {"code": "partiel", "texte": f"{t} · {aire(op['recouvrement'])} déjà comptés"}
        return {"code": "ajoute", "texte": t}
    plus = []
    if (op.get("deja_vide") or 0.0) > 0.0:
        plus.append(f"{aire(op['deja_vide'])} déjà vide")
    if (op.get("deborde") or 0.0) > 0.0:
        plus.append(f"{aire(op['deborde'])} hors matière")
    if plus:
        return {"code": "partiel", "texte": " · ".join([t] + plus)}
    return {"code": "enleve", "texte": t}


def lignes(doc: Dict, resultat: Dict, cotes: Optional[Sequence[Dict]] = None) -> List[Dict]:
    """Une ligne par opération de l'historique, dans l'ordre : {objet, rang, numero, mots, texte, effet} — le volet
    Opérations de l'écran, le tableau et le titre de la note (une source)."""
    ops = {op["objet"]: op for op in resultat.get("operations") or ()}
    liens = resultat.get("liens") or ()
    out = []
    for rang, o in enumerate(doc.get("objets") or ()):
        mots = phrase(o, doc, cotes, liens)
        out.append({"objet": o["id"], "rang": rang, "numero": numero(o["id"]), "mots": mots, "texte": texte(mots),
                    "effet": effet(ops.get(o["id"]))})
    return out


def total(resultat: Dict) -> str:
    """La ligne qui ferme le volet : « = section 303,74 cm² »."""
    return "= section " + (aire(resultat["A"]) + NBSP + "cm²" if resultat.get("ok") else "vide")


def titre(doc: Dict, resultat: Dict, cotes: Optional[Sequence[Dict]] = None) -> str:
    """Le titre de la note : les phrases des opérations, dans l'ordre, séparées d'un point-virgule (le « · » reste
    celui de l'intérieur d'une phrase), la première avec sa majuscule (« Tube Ø 1 100 × 10,2 ; entaille 150 arc ext. à
    90° · ×3 autour du centre »)."""
    morceaux = []
    for k, li in enumerate(lignes(doc, resultat, cotes)):
        t = li["texte"]
        morceaux.append(t if k == 0 or t[:1].isdigit() or t[:2].isupper() else t[:1].lower() + t[1:])
    return " ; ".join(morceaux) if morceaux else "section vide"


# ================================================================================================ les cotes
def _objet(doc: Dict, ident) -> Optional[Dict]:
    return next((o for o in doc.get("objets") or () if o["id"] == ident), None)


def texte_cote(c: Dict, doc: Dict) -> str:
    """Le texte d'une cote (rdm/section_cotes.cotes) sur le dessin, de la forme de ce qu'elle mesure : « Ø 1 100 × 10,2 »,
    « HEA 200 », « Plat 220 × 12 », « ◠ 150 · R ext 550 », « ⌐ 150 · R ext 550 », « 90° », « ×3 · 120° », « entraxe 300 »,
    « 250 au-dessus des centres », « décalage 25 », « 95 du bas », « 50 jusqu'au bord », « y = −150 », « t 10,2 »."""
    unite = doc.get("unite", "mm")
    L = lambda x: longueur(x, unite)                      # noqa: E731
    s, v, cle = c["sorte"], c["valeur"], c["cle"]
    nom = cle.split(":", 1)[1] if ":" in cle else cle
    o = _objet(doc, c["objet"]) or {"forme": {}, "role": "plein", "id": c["objet"]}
    f = o["forme"]
    if s == "designation":
        t = f.get("type")
        if t == "tube":
            return f"Ø {L(f.get('d'))} × {L(f.get('t'))}"
        if t == "rond":
            return f"Rond Ø {L(f.get('d'))}"
        if t in ("plat", "rect"):
            return f"Plat {L(f.get('b'))} × {L(f.get('h'))}"
        if t == "tube_rect":
            return f"{L(f.get('b'))} × {L(f.get('h'))} × {L(f.get('t'))}"
        if t == "profil":
            return str(v)
        if t == "secteur":
            return f"R {L(v)}"
        if t == "contour":
            return f"{v} sommets"
        return str(v)
    if s in ("arc", "corde"):
        ref = c.get("ref") or {}
        r = ref.get("rayon", "ext")
        rayon = RAYONS_COTE.get(r, "R") + " " + L(c.get("rayon"))
        return f"{ARC if s == 'arc' else CORDE} {L(v)} · {rayon}"
    if s == "angle":
        return angle(v)
    if s == "repetition":
        if c.get("centre") is not None:
            return f"×{v} · {angle(c.get('pas'))}"
        return f"×{v} · pas {L(c.get('pas'))}"
    if s == "pas":
        return "pas " + (angle(v) if c.get("unite") == "°" else L(v))
    if s == "entraxe":
        return f"entraxe {L(v)}"
    if s == "hauteur":
        li = {"hauteur": v, "normale": c.get("normale")}
        return f"{L(abs(v))} {_sens_hauteur(li)} des centres"
    if s == "decalage":
        return f"décalage {L(v)}"
    if s == "coupe":
        return f"{L(v)} {COUPES.get(nom, nom)}"
    if s == "position":
        return f"{nom} = {L(v)}"
    if s == "rayon":
        return f"R {L(v)}"
    if s == "sommet":                                       # (la table « Sommets » d'un contour)
        return f"{c.get('axe', nom[:1])} = {L(v)}"
    if s == "rayon_arete":
        return f"R {L(v)}" if v else "segment"
    if s == "dimension":
        if nom == "d":
            return f"Ø {L(v)}"
        return f"{nom} {L(v)}"
    return L(v) if isinstance(v, (int, float)) else str(v)


def nom_objet(o: Dict) -> str:
    """Le nom court d'un objet, avec son numéro : « Tube ① », « Entaille ② », « HEA 200 ① », « Trou ③ » — « Lequel ? »."""
    f, t = o["forme"], o["forme"].get("type")
    if t == "profil":
        base = ecrite(f["nom"]) if f.get("nom") else "Profilé"
    elif o["role"] == "trou" and t not in ("entaille",):
        base = "Trou"
    else:
        base = NOMS.get(t, str(t))
    return f"{base} {numero(o['id'])}"


def titre_cote(c: Dict, doc: Dict) -> str:
    """Le titre de la saisie d'une cote : « Tube · Ø », « Entaille · largeur », « Tube ② · hauteur sur la médiatrice »."""
    o = _objet(doc, c["objet"])
    nom = c["cle"].split(":", 1)[1] if ":" in c["cle"] else c["cle"]
    base = nom_objet(o).rsplit(" ", 1)[0] if o else "Objet"
    if c.get("sorte") == "sommet":
        return f"{base} · sommet {int(c.get('sommet', 0)) + 1} · {c.get('axe', nom[:1])}"
    if c.get("sorte") == "rayon_arete":
        return f"{base} · arête {int(c.get('arete', 0)) + 1} · R"
    return f"{base} · {NOMS_COTES.get(nom, nom)}"


def options(c: Dict) -> List[Dict]:
    """Les puces d'une cote (rdm/section_cotes : « choix ») avec leur texte : [{groupe, options: [{valeur, texte}],
    actif}] — « ◠ arc | ⌐ corde », « ext | moy | int », « radiaux | parallèles »."""
    noms = {"arc": f"{ARC} arc", "corde": f"{CORDE} corde", "ext": "ext", "moy": "moy", "int": "int", "radiaux": "radiaux",
            "paralleles": "parallèles"}
    return [{"groupe": g["groupe"], "options": [{"valeur": x, "texte": noms.get(x, str(x))} for x in g["options"]],
             "actif": g.get("actif")} for g in c.get("choix") or ()]


def borne(c: Dict, doc: Dict) -> Optional[str]:
    """La borne qu'une valeur tapée ne peut pas franchir, dite dans le pavé : « t < 550 », « largeur < 3 455,752 »,
    « n de 2 à 361 » ; None sans borne utile (une longueur > 0 va de soi)."""
    nom = c["cle"].split(":", 1)[1] if ":" in c["cle"] else c["cle"]
    lib = NOMS_COTES.get(nom, nom)
    unite = doc.get("unite", "mm")
    mx, mn = c.get("max"), c.get("min")
    fmt = (lambda x: str(int(x))) if c.get("entier") else (angle if c.get("unite") == "°" else (lambda x: longueur(x, unite)))
    if mx is not None and mn not in (None, 0, 0.0):
        return f"{lib} entre {fmt(mn)} et {fmt(mx)}"
    if mx is not None:
        return f"{lib} < {fmt(mx)}"
    if mn not in (None, 0, 0.0):
        return f"{lib} > {fmt(mn)}"
    return None


def nom_accroche(a: Dict) -> str:
    """Le nom d'une accroche (rdm/section_cotes.accroches), écrit à côté de son repère : « quadrant 90° », « quadrant
    int. 270° », « sur l'axe y », « médiatrice », « milieu »."""
    t = a.get("type")
    if t == "quadrant":
        return "quadrant " + ("int. " if a.get("cercle") == "int" else "") + angle(a.get("angle"))
    if t == "intersection" and a.get("axe"):
        return f"sur l'axe {a['axe']}"
    if t == "axe":
        return f"axe {a.get('axe', '')}".strip()
    return NOMS_ACCROCHES.get(t, str(t))


def message(s: Dict, doc: Optional[Dict] = None) -> str:
    """La ligne courte d'un signalement : le message du moteur quand il en écrit un, sinon composé ici (liens)."""
    if s.get("message"):
        return str(s["message"])
    code = s.get("code")
    o = _objet(doc or {}, s.get("objet")) if doc else None
    qui = nom_objet(o) if o else (numero(s["objet"]) if isinstance(s.get("objet"), int) else "")
    raison = RAISONS_LIEN.get(s.get("raison"), s.get("raison") or "")
    if code == "lien_rompu":
        return f"Lien de {qui} retiré : {raison} ; la pièce garde sa place."
    if code == "lien_indefini":
        return f"Lien de {qui} en attente : {raison} ; la pièce ne bouge pas."
    return f"{code} : {qui}".strip(" :")


def proposition(s: Dict) -> str:
    """Le texte de la pilule d'une proposition (rdm/section_suggestions) : « ×3 autour du centre », « Symétrique »."""
    if s.get("type") == "polaire":
        return f"×{s.get('n')} autour du centre"
    if s.get("type") == "miroir":
        return "Symétrique"
    return f"×{s.get('n')} en ligne"


# ================================================================================================ la scène
COTES_V = {"haut": "haut", "bas": "bas", "droite": "droite", "gauche": "gauche", "1+": "1+", "1-": "1\u2212", "2+": "2+",
           "2-": "2\u2212"}


def _fibre_txt(r: Dict, cote_: str, unite: str = "mm") -> Tuple[str, str, str]:
    """(« v haut = 544,894 », « avant : 550 · enlevée par ② », « 5,106 ») d'une fibre du résultat — le côté est dit :
    la note montre les quatre à la fois. Dans l'unité de l'affichage, comme les cotes qu'elles côtoient."""
    f = r["fibres"][cote_]
    v = f"v {COTES_V.get(cote_, cote_)} = {longueur(f['v'], unite)}"
    og = f.get("origine") or {}
    avant = ecart = ""
    if og.get("ecart", 0.0) > 0.0:
        u = f["direction"]
        k = 1 if abs(u[1]) >= abs(u[0]) else 0          # haut et bas : la cote z de la fibre ; droite et gauche : y
        par = f.get("enlevee_par") or []
        avant = f"avant : {longueur(og['point'][k], unite)}" + (" · enlevée par " + ", ".join(numero(e["objet"], e["copie"]) for e in par) if par else "")
        ecart = longueur(og["ecart"], unite)
    return v, avant, ecart


def textes_scene(doc: Dict, resultat: Dict, cotes: Sequence[Dict]) -> Dict[str, str]:
    """Le texte de chaque étiquette de la scène (rdm/section_scene.scene, ses clés) : les cotes, les numéros des outils
    (② ②′ ②″), G, O, les axes, et l'explication de chaque fibre (v, la fibre d'origine enlevée, l'écart). Une source pour
    les pastilles de l'écran et le croquis de la note."""
    out: Dict[str, str] = {c["cle"]: texte_cote(c, doc) for c in cotes}
    for op in resultat.get("operations") or ():
        for li in op.get("copies") or ():
            out[f"n:{li['objet']}:{li['copie']}"] = numero(li["objet"], li["copie"])
    out.update({"G": "G", "O": "O", "axe:y": "y", "axe:z": "z", "axe:1": "1", "axe:2": "2"})
    if resultat.get("ok"):
        for k, f in (resultat.get("fibres") or {}).items():
            if not f or f.get("W") is None:
                continue
            v, avant, ecart = _fibre_txt(resultat, k, doc.get("unite", "mm"))
            out[f"v:{k}"] = v
            if avant:
                out[f"origine:{k}"] = avant
                out[f"ecart:{k}"] = ecart
    return out


# ================================================================================================ la torsion
# les grandeurs de rdm/section_torsion, dans l'ordre où on les dit (Av : A_v,y et A_v,z ensemble). Le SYMBOLE de chacune
# est posé par celui qui écrit (HTML à l'écran, mini-LaTeX dans la note) ; ici : les valeurs, la méthode, la raison.
TORSION = ("It", "Iw", "centre_cisaillement", "Av")


def raison_courte(raison: Optional[str]) -> str:
    """La raison d'une grandeur non calculée : sa première proposition (le pourquoi, sans la méthode qu'il faudrait)."""
    return (raison or "hors du domaine de la méthode").split(";")[0].strip()


def torsion(r: Dict, unite: str = "mm") -> List[Dict]:
    """Ce que la section dit de la torsion, du gauchissement, du centre et des aires de cisaillement (cahier § 4 : chaque
    valeur avec sa méthode, ou « non calculé » avec la raison) — UNE liste pour le volet Détails et pour le bloc
    « Torsion » de la note : [{"cles": ["It"], "valeur": "61,14 cm⁴", "methode": …, "raison": None}, {"cles": ["Iw",
    "centre_cisaillement", "Av"], "valeur": None, "methode": None, "raison": "pièces séparées : …"}]. Les grandeurs non
    calculées pour la MÊME raison sont dites ensemble, une fois."""
    t = r.get("torsion") or {}
    f = UNITES.get(unite, UNITES["mm"])[0]
    out: List[Dict] = []

    def dire(cle: str, valeur: Optional[str], methode: Optional[str], raison: Optional[str]) -> None:
        if valeur is None and out and out[-1]["valeur"] is None and out[-1]["raison"] == raison:
            out[-1]["cles"].append(cle)
            return
        out.append({"cles": [cle], "valeur": valeur, "methode": methode, "raison": raison})

    for cle in TORSION:
        if cle == "Av":
            ay, az = t.get("Av_y") or {}, t.get("Av_z") or {}
            if ay.get("valeur") is not None and az.get("valeur") is not None:
                dire(cle, f"{aire(ay['valeur'])} ; {aire(az['valeur'])}{NBSP}cm²", ay.get("methode") or az.get("methode"), None)
            else:
                dire(cle, None, None, raison_courte(ay.get("raison") or az.get("raison")))
            continue
        x = t.get(cle) or {}
        v = x.get("valeur")
        if v is None:
            dire(cle, None, None, raison_courte(x.get("raison")))
        elif cle == "It":
            dire(cle, f"{inertie(v)}{NBSP}cm⁴", x.get("methode"), None)
        elif cle == "Iw":
            dire(cle, f"{nombre(v / 1e6)}{NBSP}cm⁶", x.get("methode"), None)
        else:
            nd = {"mm": 2, "cm": 3, "m": 5}.get(unite, 2)
            dire(cle, f"({nombre(v[0] / f, nd)} ; {nombre(v[1] / f, nd)}){NBSP}{unite}", x.get("methode"), None)
    return out


def nom_torsion(cles: Sequence[str], symboles: Dict[str, str], valeur: bool = True) -> str:
    """Le nom d'une ligne de ``torsion`` : « I_t », « I_w, centre et aires de cisaillement » ; ``symboles`` : le symbole de
    It, Iw et Av chez celui qui écrit (« I<sub>t</sub> », « $I_t$ »…)."""
    noms = [symboles[k] for k in cles if k in ("It", "Iw")]
    if "centre_cisaillement" in cles and "Av" in cles:
        noms.append("centre et aires de cisaillement")
    elif "centre_cisaillement" in cles:
        noms.append("centre de cisaillement")
    elif "Av" in cles:
        noms.append(symboles["Av"] if valeur else "aires de cisaillement")
    return ", ".join(noms)


def non_calcule(cles: Sequence[str]) -> str:
    """« non calculé », accordé : « non calculés » (plusieurs), « non calculées » (les aires seules)."""
    if list(cles) == ["Av"]:
        return "non calculées"
    return "non calculés" if len(cles) > 1 else "non calculé"


# ================================================================================================ les résultats
def resultats(r: Dict) -> Dict[str, str]:
    """Les nombres des résultats tels que l'écran les écrit (bande, colonne, rose) et que la note les reprend : A, masse,
    poids, G, Iy, Iz, Iyz, I1, I2, α, Ip, iy, iz, W des quatre côtés (et des axes principaux), Wpl et leurs axes, It."""
    if not r.get("ok"):
        return {}
    out = {"A": aire(r["A"]), "masse": masse(r["masse"]), "poids": nombre(r["poids"], 3), "rho": nombre(r["rho"], 0),
           "G": f"{nombre(r['yG'])} ; {nombre(r['zG'])}", "yG": nombre(r["yG"]), "zG": nombre(r["zG"]),
           "Iy": inertie(r["Iy"]), "Iz": inertie(r["Iz"]), "Iyz": inertie(r["Iyz"]), "I1": inertie(r["I1"]), "I2": inertie(r["I2"]),
           "alpha": nombre(r["alpha_deg"]), "Ip": inertie(r["Ip"]), "iy": nombre(r["iy"]), "iz": nombre(r["iz"])}
    for k, f in (r.get("fibres") or {}).items():
        out[f"W:{k}"] = module(f.get("W")) if f.get("W") is not None else "—"
    if r.get("Wpl_y") is not None:
        out.update({"Wpl_y": module(r["Wpl_y"]), "z_pl": nombre(r["z_pl"]), "Wpl_z": module(r["Wpl_z"]), "y_pl": nombre(r["y_pl"])})
    it = ((r.get("torsion") or {}).get("It") or {}).get("valeur")
    out["It"] = inertie(it) if it is not None else "—"
    return out
