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
  (« kit » : strictement celui de l'export d'origine, tests/outils_notes/etalon_kit.py).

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
# … et les genres dont les lignes de FORMULE sont écrites par le même kit (``acier.substitution.imprime`` : trois chiffres utiles,
# zéros ôtés) au milieu d'une note qui écrit le reste autrement : le garde-corps, seul ou dans une note à plusieurs cas. Le
# résultat d'une FORMULE y est exact (« M_p = Z·m = 3,42 × 20,47/10³ = 0,07 kN·m » pour 0,0700074 — 27/12/2026, réunion de l'étape
# 5 : le juge se trompait) ; ses phrases et ses tableaux restent jugés (« V = 0,675 kN, M = 0,07 kN·m » pour 0,0675).
FORMULES_DU_KIT = ("garde_corps", "cas")
FORMULE = "formule"                # (la sorte que ``texte_entier`` donne à une ligne posée par ``riche.formule_calee``)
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
    # (31/12/2026) les deux notes nouvelles impriment les formules de l'écran, à la lettre (tests/test_note_age.py, test_note_taux.py) :
    # sa garde (tests/test_ecritures_ecran.py, règle 3) y excuse un TERME et un résultat que la ligne suivante reprend
    ("age", re.compile(r"= "), "un terme de formule de la maturité garde cinq chiffres significatifs, comme à l'écran"),
    ("taux", re.compile(r"= "), "la masse d'acier majorée, terme du taux et de la masse par mètre, s'écrit comme à l'écran"),
    ("taux", re.compile(r"^\d+,\d{3}(?:[\u202f\u00a0 ]m³)?$"), "le volume de béton s'écrit au litre, comme à l'écran"),
    ("flambement", re.compile(r"^χ\w* = 1 / "), "φ garde trois décimales dans la formule de χ, comme à l'écran"),
    ("sol", re.compile(r"/ 0,\d{5} = "), "le tassement, terme de k = q / w, s'écrit au centième de millimètre, en mètres, comme à l'écran"),
    ("sol", re.compile(r"^\d+,\d{3}$"), "le tassement d'une tranche s'écrit au millième de millimètre, comme à l'écran"),
    ("catalogue", re.compile(r"[/×]"), "un terme d'une formule du catalogue garde ses décimales, comme dans la fenêtre du profilé"),
]
# … et les petites valeurs VOULUES : une donnée exacte, d'un seul chiffre, qui n'est pas une saisie de la note
PETITES_VOULUES = [("catalogue", re.compile(r"différences finies, pas "), "le pas de la grille de Saint-Venant, écrit avec la méthode de I_t")]

# CE QUI ATTEND UNE AUTRE PART de l'étape 5 (part E2 : les dessins des notes, la note du garde-corps) : {« genre · motif » : raison}.
# LE CLIQUET (tests/test_point_decimal_notes.py) : cette liste ne fait que RÉTRÉCIR ; la fusion la VIDE (ses clés en toutes
# lettres : le cliquet relit chaque version versée). VIDÉE le 27/12/2026, à la réunion de l'étape 5 : trois noms ne trouvaient plus
# rien au corpus entier ; le quatrième (« u max = 0,08 mm », la déformée de la cornière : quatre lieux) a été corrigé à sa source.
PAS_ENCORE_NOMBRES = {}
# … et la même liste pour le motif des milliers, entré après elle (son cliquet à elle) — VIDÉE le même jour : le dessin du pied de
# poteau était corrigé, il restait huit lieux d'une alerte du même moteur (« 2·FC,Rd = 2267 kN »), corrigée à sa source
PAS_ENCORE_MILLIERS = {}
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


def _textes(v, out, prof=0):
    """Les TEXTES d'un argument d'entrée qui portent un « < » ou un « & » (un nom tapé « Note <b>/RDC »), à tout niveau."""
    if prof > 14:
        return
    if isinstance(v, str):
        if ("<" in v or "&" in v) and len(v) <= 200:
            out.add(" ".join(v.split()))
    elif isinstance(v, dict):
        for x in v.values():
            _textes(x, out, prof + 1)
    elif isinstance(v, (list, tuple, set)):
        for x in v:
            _textes(x, out, prof + 1)
    elif getattr(v, "__dict__", None):
        _textes(v.__dict__, out, prof + 1)


def cles(valeurs):
    """Les valeurs saisies, à chaque facteur d'unité (kN → N, m → mm…), en clés comparables."""
    return {f"{abs(x) * f:.7g}" for x in valeurs for f in FACTEURS}


def saisies(doc):
    """Les clés des saisies de la note (``cles``) ; vide pour un document d'essai, qui n'a pas d'entrée."""
    return _lues(doc)[0]


def tapes(doc):
    """Les TEXTES TAPÉS de la note qui portent un « < » ou un « & » (``_textes``) ; pour un document d'essai, son attribut
    ``tapes``."""
    return _lues(doc)[1]


def tape(doc, t, i, j):
    """Le morceau ``t[i:j]`` d'une ligne lue (une balise, une entité) est-il DANS un texte tapé que la ligne répète ?
    (27/12/2026, réunion de l'étape 5 — le juge se trompait) Un nom saisi s'imprime tel que tapé : des suites tapent une
    balise dans le nom d'une note pour le prouver (« Note <b>/RDC »), et la règle des valeurs non écrites, qui lit depuis la
    réunion une balise imprimée telle quelle, prenait ce nom pour un texte du moteur. Jugé sur le texte AUTOUR du morceau :
    ce qui le précède dans le texte tapé le précède dans la ligne, ce qui le suit y commence de même (un nom tronqué par
    « … » en garde le début)."""
    ligne, m = " ".join(t[:i].split()), t[i:j]
    apres = " ".join(t[j:].split())
    for s_ in tapes(doc):
        q = s_.find(m)
        while q >= 0:
            av, ap = s_[:q].strip(), s_[q + len(m):].strip()
            if ligne.endswith(av) and (not ap or apres.startswith(ap[:2])):
                return True
            q = s_.find(m, q + 1)
    return False


def _lues(doc):
    """(les clés des saisies, les textes tapés) de l'entrée de la note — lue une fois par document."""
    dossier, k = getattr(doc, "_d1", None), (doc.meta or {}).get("entree")
    if dossier is None or k is None:
        return set(getattr(doc, "saisies", ())), set(getattr(doc, "tapes", ()))
    if (dossier, k) not in _SAISIES:
        if dossier not in _ENTREES:
            chemin = os.path.join(dossier, "entrees.pkl")
            _ENTREES.clear()
            if os.path.isfile(chemin):
                with open(chemin, "rb") as fh:
                    _ENTREES[dossier] = pickle.load(fh)        # noqa: S301 — les entrées du corpus, écrites par la sonde
            else:
                _ENTREES[dossier] = {}
        out, textes = set(), set()
        e = _ENTREES[dossier]
        e = e.get(k) if isinstance(e, dict) else (e[k] if isinstance(k, int) and k < len(e) else None)
        if e is not None:
            try:
                args = pickle.loads(e["args"])                 # noqa: S301
                _nombres(args, out)
                _textes(args, textes)
            except Exception:                                  # une entrée qui ne se relit pas : rien n'est excusé pour elle
                out, textes = set(), set()
        _SAISIES.clear()
        _SAISIES[(dossier, k)] = (cles(out), textes)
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


def _voulue(genre, t, page, liste=VOULUES):
    for g, ctx, _raison in liste:
        if g != genre:
            continue
        if ctx is None or (hasattr(ctx, "search") and ctx.search(t)):
            return True
        if ctx == "tableau des combinaisons" and re.fullmatch(r"[−\d\u202f\u00a0 ]+,\d{3}", t.strip()) \
                and any("combinaison" in x[4].lower() for x in page["lignes"]):
            return True
    return False


def lieux(doc, zone=None, sorte=None):
    """{id(ligne lue): [(début, fin, motif)]} des nombres fautifs de ``doc``. ``zone(page, ligne, i)`` : la zone du caractère
    (« dessin », « cartouche »…), pour les notes A3 (``texte_entier.Textes.zone``) ; ``sorte(page, ligne, i)`` : d'où vient
    son texte entier (``texte_entier.SORTES``), pour les formules du kit (``FORMULES_DU_KIT``)."""
    genre = (doc.meta or {}).get("genre") or ""
    connues = saisies(doc)
    out, grandeurs = {}, {}
    zone = zone or (lambda page, ln, i: None)
    sorte = sorte or (lambda page, ln, i: None)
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
                if "," not in s or utiles(s) != 1 or _saisi(s, connues) or _voulue(genre, t, p, PETITES_VOULUES):
                    continue
                if genre in A3 and re.search(r"[=≤≥<>]\s*[−-]?$", t[:m.start(1)]) and zone(p, ln, m.start(1)) != "dessin":
                    continue                                   # une ligne de calcul A3 : quatre chiffres, exacts
                if genre in FORMULES_DU_KIT and re.search(r"=\s*[−-]?$", t[:m.start(1)]) and sorte(p, ln, m.start(1)) == FORMULE:
                    continue                                   # le résultat d'une formule du kit : trois chiffres, zéros ôtés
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
    ("age", [], ["fcm(tp) = βcc·fcm = 0,76991 · 38 = 29,26 MPa"], []),                  # un terme de formule, celui de l'écran
    ("age", [], ["Décoffrage 10,729 j"], [("10,729", MOTIF_TROP)]),
    ("taux", [], ["T = Ms,maj / Vc = 227,937 / 2,52 = 90,5 kg/m³", "14,940", "32,760 m³"], []),
    ("taux", [], ["Total majoré 227,937 kg"], [("227,937", MOTIF_TROP)]),
    ("flambement", [], ["χz = 1 / φ + φ2 − λ̄2 = 1 / 13,972 + 13,9722 − 5,1292"], []),
    ("flambement", [], ["φz = 13,9722"], [("13,9722", MOTIF_TROP)]),
    ("sol", [], ["k = qnet / w = 112,0 / 0,10015 = 1 118 kN/m³", "31,074"], []),
    ("sol", [], ["Tassement 31,074 mm"], [("31,074", MOTIF_TROP)]),
    ("catalogue", [], ["1,703/1,3451", "π × (11,434 − (11,43 − 2 × 0,63)4)/32"], []),
    ("catalogue", [], ["1,3451 cm³"], [("1,3451", MOTIF_TROP)]),
    ("catalogue", [], ["Saint-Venant, différences finies, pas 0,3 mm"], []),
    ("catalogue", [], ["t = 0,3 mm"], [("0,3", MOTIF_PETITE)]),
    ("poutre", [], ["M = 12,3456 kNm"], [("12,3456", MOTIF_TROP)]),
    ("fondation_grue", [], ["RA,max = 1057,8 kN"], [("1057,8", MOTIF_MILLIERS)]),
    ("fondation_grue", [], ["RA,max = 1 057,8 kN"], []),
    ("assemblages", [], ["= 2065718 mm³"], [("2065718", MOTIF_MILLIERS)]),
    ("dalle", [], ["As,max = 0,04 · 1 000 · 200 = 8000 mm2"], [("8000", MOTIF_MILLIERS)]),
    ("corniere", [], ["EN 1993-1-1 § 6.2.1(5) ; ISO 7089 ; ANB:2018 (corrigendum 2009)"], []),
    ("kit", [], ["1373 mm²"], []),                                                       # l'étalon figé du kit
]
