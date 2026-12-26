# -*- coding: utf-8 -*-
"""Le JUGE des NOMBRES d'une note (lot DH, étape 5, S3 points 7, 7 bis et 10 — décisions du bureau du 23/12/2026) : une valeur
calculée n'a ni trop peu de chiffres, ni ceux d'une saisie ; une valeur d'au moins quatre chiffres se lit avec ses milliers. Il
lit le PDF rendu, comme le juge du point (``juge_point.fautes`` l'appelle), et les SAISIES de la note (les arguments de l'entrée
du corpus) : une valeur saisie s'écrit telle que tapée, ses décimales ne sont jamais jugées ici.

QUATRE MOTIFS, mesurés au corpus complet de la fin de l'étape 4 (2 860 documents) avant d'entrer :
- ``MOTIF_PETITE`` : une valeur CALCULÉE réduite à UN chiffre utile devant son unité (« M = 0,07 kN·m » pour 0,0675 : 3,7 %
  d'écart pour qui relit le calcul à la main ; « 0,8 mm (L/3 714) ») ou écrite nulle quand elle ne l'est pas (« 0,0 mm
  (L/> 100 000) »). L'écrivain du site en garde trois (``acier.ecriture.calculee``). Dans une note A3 ou du bois, le résultat d'une
  ligne de calcul (« = 0,8 kNm ») porte quatre chiffres significatifs, ses zéros ôtés : il est exact, il n'est pas jugé ;
- ``MOTIF_DEUX_PRECISIONS`` : la même grandeur, avec la même unité, écrite deux fois dans un document, dont une à moins de
  trois chiffres utiles qui n'est que l'arrondi de l'autre, à plus de 0,5 % (« V = 0,51 kN » et « V = 0,514 kN ») ;
- ``MOTIF_TROP`` : une valeur CALCULÉE écrite avec les décimales d'une SAISIE — trois décimales au moins et cinq chiffres
  significatifs au moins (« 95,0018 limite » : la régression de la SAF à l'étape 4 ; « 1 028,571 » pour 7200/7 ;
  « espacement 75,664 mm »). Les écritures VOULUES à autant de chiffres sont NOMMÉES (``VOULUES``), par genre et par contexte,
  chacune avec sa raison ;
- ``MOTIF_MILLIERS`` : une valeur d'au moins quatre chiffres devant son unité, sans l'espace de ses milliers (« = 1057,8 kN »,
  « 2065718 mm³ ») — 20 512 lieux dans huit genres de notes, à côté de tableaux qui écrivent « 1 057,8 » ; le kit la pose
  (``acier.ecriture.milliers``). Le jeu d'essai FIGÉ du kit, qui n'est la note d'aucun module, en est exclu par son genre
  (« kit » : strictement celui de l'export d'origine, ndc_pdf/data.py).

Ce que les autres parts de l'étape corrigent en même temps est NOMMÉ dans ``PAS_ENCORE_NOMBRES`` et ``PAS_ENCORE_MILLIERS`` (deux
listes qui ne font que rétrécir : tests/test_point_decimal_notes.py) et compté, jamais inscrit à un registre."""
import os
import pickle
import re

MOTIF_PETITE = "petite valeur calculée réduite à un chiffre utile"
MOTIF_DEUX_PRECISIONS = "même grandeur à deux précisions, dont une à moins de trois chiffres utiles"
MOTIF_TROP = "valeur calculée écrite avec les décimales d'une saisie"
MOTIF_MILLIERS = "valeur d'au moins quatre chiffres sans l'espace de ses milliers"
MOTIFS = (MOTIF_PETITE, MOTIF_DEUX_PRECISIONS, MOTIF_TROP, MOTIF_MILLIERS)

# les genres dont une ligne de calcul imprime quatre chiffres significatifs, zéros ôtés : les notes A3 de l'acier
# (acier/note_a3) et la note du bois (bois/poutre/note._val) — « = 0,8 kNm », « = 0,9 kN/m » y sont exacts
A3 = ("assemblages", "corniere", "profil", "soudures", "bois")
UNITE = r"(?:kN[·.]m/m|kNm/m|kN[·.]m|kNm|kN/m²|kN/m|kN|N/mm²|N/mm|MPa|mm²|mm³|mm⁴|mm|cm²|cm³|cm⁴|cm|m)(?![\w²³⁴/·])"
_ESP = "[\u202f\u00a0 ]"
_ENTIER = rf"(?:\d{{1,3}}(?:{_ESP}\d{{3}})+|\d+)"
_NOMBRE = rf"(?<![\d,.\w]){_ENTIER}(?:,\d+)?(?![\d]|,\d)"
_AVEC_UNITE = re.compile(rf"({_NOMBRE}){_ESP}*{UNITE}")
_NUL_MAIS_RAPPORTE = re.compile(rf"(?<![\d,.])(0,0+){_ESP}*mm \(L/")
_GRANDEUR = re.compile(rf"(?<![\w·×/^)])([^\W\d_][\w,′'‖∥⊥₀-₉]{{0,11}}) = ([−-]?)({_NOMBRE}){_ESP}*({UNITE})")
_TROP = re.compile(rf"(?<![\d,.])({_ENTIER}),(\d{{3,}})(?!\d|,\d)")
# (l'exposant d'une unité, « mm² », se lit aussi « mm2 » : le kit le compose en petit)
_SANS_MILLIERS = re.compile(rf"(?<![\d,.\w/])(?<!\d{_ESP})(\d{{4,}}(?:,\d+)?){_ESP}?"
                            r"(?:kNm|kN|MN|N|[mc]m[²³⁴234]?|m[²³234]?|kg|MPa|GPa)(?!\w)")
ETALON = "kit"                   # le jeu d'essai figé du kit (tests/test_export_pdf_ndc.py)

# les écritures VOULUES à cinq chiffres et plus : (genre, contexte, raison) — le contexte se cherche dans la LIGNE lue ; None :
# tout le genre
VOULUES = [
    ("sections", None, "la Section quelconque écrit ses grandeurs à quatre décimales (docs/bibliotheque : la fiche et la note)"),
    ("fondation_grue", re.compile(r"[×=/|+]| − "), "un terme de formule des fondations de grue garde cinq chiffres significatifs"),
    ("saf", re.compile(r"0,26 × \d"), "f_ctm dans A_s,min = 0,26·f_ctm/f_yk·b·h : le terme garde cinq chiffres significatifs"),
    ("saf", "tableau des combinaisons", "les efforts des combinaisons (SAF) s'écrivent au millième de kN, comme dans le fichier"),
    ("bois", re.compile(r"^\d+,\d{3}$"), "le tableau des combinaisons écrit p_d au millième de kN/m, comme l'écran"),
    ("profil", re.compile(r"facteur π·√"), "le facteur de la doc historique, écrit à côté de sa valeur publiée"),
    ("soudures", re.compile(r"^M[xyz],G [+−]"), "le moment au centre des gorges s'écrit au millième de kN·m sur le croquis, comme sur la "
                                              "carte de l'écran"),
]

# CE QUI ATTEND UNE AUTRE PART de l'étape 5 (part E2 : les dessins des notes, la note du garde-corps) : {« genre · motif » : raison}.
# LE CLIQUET (tests/test_point_decimal_notes.py) : cette liste ne fait que RÉTRÉCIR ; la fusion la VIDE (ses clés en toutes
# lettres : le cliquet relit chaque version versée).
PAS_ENCORE_NOMBRES = {
    "corniere · petite valeur calculée réduite à un chiffre utile": "« u max = 0,08 mm », le dessin de la déformée (étape 5, part E2)",
    "corniere · même grandeur à deux précisions, dont une à moins de trois chiffres utiles": "« e1 = 38 mm » au cartouche du plan, « 37,5 » en page 2 (étape 5, part E2)",
    "assemblages · même grandeur à deux précisions, dont une à moins de trois chiffres utiles": "« T = 35 kN », le dessin du pied de poteau (étape 5, part E2)",
    "garde_corps · valeur calculée écrite avec les décimales d'une saisie": "« 1 028,571 », la largeur d'influence du tableau des montants (étape 5, part E2)",
}
# … et la même liste pour le motif des milliers, entré après elle (son cliquet à elle)
PAS_ENCORE_MILLIERS = {
    "assemblages · valeur d'au moins quatre chiffres sans l'espace de ses milliers": "« C = 4300 kN », le dessin du pied de poteau (étape 5, part E2)",
}
TROUVES_PAS_ENCORE = {}

FACTEURS = (1, 10, 100, 1000, 1e4, 1e6, .1, .01, .001, 1e-4, 1e-6, .5, 2)
_ENTREES = {}                    # {dossier des rendus : ses entrées}
_SAISIES = {}                    # {(dossier, entrée) : ses saisies} — la dernière seulement (les documents se suivent)


def _nombres(v, out, prof=0):
    """Les nombres d'un argument d'entrée (l'état d'une note, un dictionnaire, un objet), à tout niveau."""
    if prof > 14 or isinstance(v, bool):
        return
    if isinstance(v, (int, float)):
        out.add(float(v))
    elif isinstance(v, str):
        if len(v) < 40:
            for x in re.findall(r"-?\d+(?:[.,]\d+)?", v):
                out.add(float(x.replace(",", ".")))
    elif isinstance(v, dict):
        for x in v.values():
            _nombres(x, out, prof + 1)
    elif isinstance(v, (list, tuple, set)):
        for x in v:
            _nombres(x, out, prof + 1)
    elif getattr(v, "__dict__", None):
        _nombres(v.__dict__, out, prof + 1)


def cles(valeurs):
    """Les valeurs saisies, à chaque facteur d'unité (kN → N, m → mm…), en clés comparables."""
    return {f"{abs(x) * f:.7g}" for x in valeurs for f in FACTEURS}


def saisies(doc):
    """Les clés des saisies de la note (``cles``) ; vide pour un document d'essai, qui n'a pas d'entrée."""
    dossier, k = getattr(doc, "_d1", None), (doc.meta or {}).get("entree")
    if dossier is None or k is None:
        return set(getattr(doc, "saisies", ()))
    if (dossier, k) not in _SAISIES:
        if dossier not in _ENTREES:
            chemin = os.path.join(dossier, "entrees.pkl")
            _ENTREES.clear()
            if os.path.isfile(chemin):
                with open(chemin, "rb") as fh:
                    _ENTREES[dossier] = pickle.load(fh)        # noqa: S301 — les entrées du corpus, écrites par la sonde
            else:
                _ENTREES[dossier] = {}
        out = set()
        e = _ENTREES[dossier]
        e = e.get(k) if isinstance(e, dict) else (e[k] if isinstance(k, int) and k < len(e) else None)
        if e is not None:
            try:
                _nombres(pickle.loads(e["args"]), out)         # noqa: S301
            except Exception:                                  # une entrée qui ne se relit pas : rien n'est excusé pour elle
                out = set()
        _SAISIES.clear()
        _SAISIES[(dossier, k)] = cles(out)
    return _SAISIES[(dossier, k)]


def _chiffres(s):
    return "".join(c for c in s if c.isdigit())


def utiles(s):
    """Les chiffres significatifs d'un nombre écrit : « 0,07 » un, « 0,0675 » trois, « 0,0 » aucun."""
    return len(_chiffres(s).lstrip("0"))


def valeur(s):
    return float(re.sub(r"[^\d,]", "", s).replace(",", "."))


def _saisi(s, connues):
    return f"{valeur(s):.7g}" in connues


def _puissance(ent, dec, connues):
    """Le dernier chiffre est-il l'exposant d'un carré ou d'un cube, que la lecture colle au nombre (« 3,273² » lu « 3,2732 ») ?"""
    if dec[-1] not in "23":
        return False
    return len(dec) == 3 or len((ent + dec[:-1]).lstrip("0")) <= 4 or f"{float(ent + '.' + dec[:-1]):.7g}" in connues


def _voulue(genre, t, page):
    for g, ctx, _raison in VOULUES:
        if g != genre:
            continue
        if ctx is None or (hasattr(ctx, "search") and ctx.search(t)):
            return True
        if ctx == "tableau des combinaisons" and re.fullmatch(r"[−\d\u202f\u00a0 ]+,\d{3}", t.strip()) \
                and any("combinaison" in x[4].lower() for x in page["lignes"]):
            return True
    return False


def lieux(doc, zone=None):
    """{id(ligne lue): [(début, fin, motif)]} des nombres fautifs de ``doc``. ``zone(page, ligne, i)`` : la zone du caractère
    (« dessin », « cartouche »…), pour les notes A3 (``texte_entier.Textes.zone``)."""
    genre = (doc.meta or {}).get("genre") or ""
    connues = saisies(doc)
    out, grandeurs = {}, {}
    zone = zone or (lambda page, ln, i: None)
    for p in doc.lecture:
        for ln in p["lignes"]:
            t = ln[4]
            if genre != ETALON:
                for m in _SANS_MILLIERS.finditer(t):
                    out.setdefault(id(ln), []).append((m.start(1), m.end(1), MOTIF_MILLIERS))
            if "," not in t and " = " not in t:
                continue
            for m in _AVEC_UNITE.finditer(t):
                s = m.group(1)
                if "," not in s or utiles(s) != 1 or _saisi(s, connues):
                    continue
                if genre in A3 and re.search(r"[=≤≥<>]\s*[−-]?$", t[:m.start(1)]) and zone(p, ln, m.start(1)) != "dessin":
                    continue                                   # une ligne de calcul A3 : quatre chiffres, exacts
                out.setdefault(id(ln), []).append((m.start(1), m.end(1), MOTIF_PETITE))
            for m in _NUL_MAIS_RAPPORTE.finditer(t):
                out.setdefault(id(ln), []).append((m.start(1), m.end(1), MOTIF_PETITE))
            for m in _GRANDEUR.finditer(t):
                if m.group(1) != "x":                          # une abscisse nomme plusieurs lieux : pas une même grandeur
                    grandeurs.setdefault((m.group(1), m.group(4)), []).append((m.group(3), ln, m.start(3), m.end(3)))
            for m in _TROP.finditer(t):
                ent, dec = _chiffres(m.group(1)), m.group(2)
                if len((ent + dec).lstrip("0")) < 5 or f"{float(ent + '.' + dec):.7g}" in connues or _puissance(ent, dec, connues):
                    continue
                if not _voulue(genre, t, p):
                    out.setdefault(id(ln), []).append((m.start(), m.end(), MOTIF_TROP))
    for vus in grandeurs.values():
        for s, ln, i, j in vus:
            if utiles(s) >= 3 or _saisi(s, connues):
                continue
            nd, v = len(s.partition(",")[2]), valeur(s)
            for s2, *_r in vus:
                w = valeur(s2)
                if utiles(s2) > utiles(s) and abs(v - w) > 0.005 * w and abs(v - w) <= 0.5 * 10 ** -nd + 1e-12:
                    if (i, j, MOTIF_PETITE) not in out.get(id(ln), []):
                        out.setdefault(id(ln), []).append((i, j, MOTIF_DEUX_PRECISIONS))
                    break
    return out


def pas_encore(doc, motif):
    """La clé de ``PAS_ENCORE_NOMBRES`` ou ``PAS_ENCORE_MILLIERS`` qui attend ce motif dans le genre de la note, ou None (et le
    compte)."""
    k = f"{(doc.meta or {}).get('genre') or ''} · {motif}"
    if k not in PAS_ENCORE_NOMBRES and k not in PAS_ENCORE_MILLIERS:
        return None
    TROUVES_PAS_ENCORE[k] = TROUVES_PAS_ENCORE.get(k, 0) + 1
    return k


# les cas de la règle : (genre, saisies, lignes d'une page, [(nombre, motif)] attendus)
CAS = [
    ("garde_corps", [0.675, 1100], ["V = 0,675 kN, M = 0,07 kN·m (efforts de calcul)"], [("0,07", MOTIF_PETITE)]),
    ("garde_corps", [0.675, 1100], ["V = 0,675 kN, M = 0,0675 kN·m (efforts de calcul)"], []),
    ("garde_corps", [0.05], ["g = 0,05 kN/m"], []),                                     # une saisie
    ("garde_corps", [], ["V = 0,51 kN, M = 0,57 kN·m", "V = 0,514 kN"], [("0,51", MOTIF_DEUX_PRECISIONS)]),
    ("garde_corps", [], ["largeur d'influence 1 028,571 mm"], [("1 028,571", MOTIF_TROP)]),
    ("garde_corps", [], ["largeur d'influence 1 029 mm"], []),
    ("profil", [], ["Flèche de service, en information : 0,8 mm (L/3 714) sous G"], [("0,8", MOTIF_PETITE)]),
    ("profil", [], ["Flèche de service, en information : 0,808 mm (L/3 714) sous G"], []),
    ("profil", [], ["Flèche de service, en information : 0,0 mm (L/> 100 000) sous G"], [("0,0", MOTIF_PETITE)]),
    ("corniere", [], ["= 0,8 kNm"], []),                                                 # une ligne de calcul A3 : exacte
    ("bois", [1.5], ["G = gs · e = 1,5 · 0,6 = 0,9 kN/m"], []),
    ("dalle", [], ["Contrainte tangentielle : 0,07 N/mm² ≤"], [("0,07", MOTIF_PETITE)]),
    ("saf", [], ["95,0018 limite"], [("95,0018", MOTIF_TROP)]),
    ("saf", [], ["95,00 limite"], []),
    ("saf", [], ["COMBINAISONS", "1 513,579"], []),                                      # le tableau des combinaisons
    ("saf", [], ["1 513,579"], [("1 513,579", MOTIF_TROP)]),
    ("soudures", [50], ["3 tronçons de 50 mm, espacement 75,664 mm ;"], [("75,664", MOTIF_TROP)]),
    ("soudures", [50], ["3 tronçons de 50 mm, espacement 75,7 mm ;"], []),
    ("soudures", [80.125], ["N = 80,125 kN"], []),
    ("soudures", [], ["Mz,G +11,885 kNm"], []),
    ("fondation_grue", [], ["Vmax = RA − pp·Ls = 563,85 − 13,737 × 2,5 = 553,8 kN"], []),
    ("sections", [], ["Iy = 349,2182 cm⁴"], []),
    ("poutre", [], ["M = 12,3456 kNm"], [("12,3456", MOTIF_TROP)]),
    ("fondation_grue", [], ["RA,max = 1057,8 kN"], [("1057,8", MOTIF_MILLIERS)]),
    ("fondation_grue", [], ["RA,max = 1 057,8 kN"], []),
    ("assemblages", [], ["= 2065718 mm³"], [("2065718", MOTIF_MILLIERS)]),
    ("dalle", [], ["As,max = 0,04 · 1 000 · 200 = 8000 mm2"], [("8000", MOTIF_MILLIERS)]),
    ("corniere", [], ["EN 1993-1-1 § 6.2.1(5) ; ISO 7089 ; ANB:2018 (corrigendum 2009)"], []),
    ("kit", [], ["1373 mm²"], []),                                                       # l'étalon figé du kit
]
