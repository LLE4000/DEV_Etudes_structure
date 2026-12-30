# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « une relation écrite dit celle du moteur » (lot DH, étape 4, Traitement — constats de relecture
« calcul » 1 à 4 et « écritures » 2, 3, le 22/12/2026 ; R10, décision du bureau du 19/12/2026).

Une relation écrite entre deux NOMBRES (« Ed ≤ Rd », « p max > fjd », « néc. > posé », « gauge p3 < … ») se lit sur ses
nombres ÉCRITS : ils doivent la dire (la règle de ``acier.formats.f_ecart`` : jamais « a < a »). Avant : « N Ed 937,43
≤ N b,z,Rd 937,4 kN » (un Ed saisi tel que saisi, R10, à côté d'un Rd au dixième), « p max = 21,91 MPa ≤ fjd = 20,4 MPa »
(« ≤ » écrit en dur), « néc. 203 > posé 203 mm² » (deux arrondis égaux sous une relation stricte), « gauge p3 88,6 ≥
102,0 mm » (une relation écrite sans être lue), « None » dans une colonne de l'écran de la grue, « Σ = 2000000000 » (la
SENTINELLE du moteur imprimée comme une valeur). La règle est écrite UNE fois (tests/outils_gardes/regle_relation.py) ;
les notes du corpus sont lues par elle au juge du point (tests/outils_notes/juge_point.py, test_point_decimal_notes).

CE QUE LA GARDE LIT, par le ROUTEUR comme l'écran (tests/outils_gardes/rejeu.py) — le texte visible, les infobulles, les
messages :
1. la règle elle-même : ses cas (``regle_relation.CAS``, ``CAS_NON_ECRITES``) ;
2. chaque cas de référence (tests/reference_refonte/cas.py) des 20 modules, la réponse de CHAQUE pas : aucune relation
   que ses nombres contredisent, aucune valeur non écrite (« None », « nan », « undefined », « null » d'un langage) ;
3. les états PROVOQUÉS où un Ed SAISI tombe entre le Rd arrondi et le Rd calculé (R10 + le départage du Rd) : le choix de
   profilé (N = 937,43 kN pour N_b,z,Rd = 937,4403 kN ; My = 151,003 kN·m pour M_c,y,Rd = 151,0047), le plat d'âme sur
   poteau (V_Ed = 468,01 kN pour V_Rd,g = 468,0174 kN) — l'écran ET la note, avec et sans les taux ;
4. les écrivains, sur leurs cas : ``acier.ecriture.decimales_ecart`` et ``relation``, la grue (``_cote``,
   ``decimales_relation``, ``cellule``), la gauge p3 des doubles cornières, la sentinelle « hors échelle » du gabarit A3 ;
5. au même balayage, chaque TABLEAU de l'écran : au téléphone, une case se lit sous le titre de SA colonne (la règle,
   tests/outils_gardes/regle_tableau.py : la charte y cache la colonne « formule » — trouvé dans la Rigidité du sol, où
   « 15,71 » MN/m³ se lisait sous « k [kN/m³] ») ;
6. des TÉMOINS DE MUTATION : chaque écrivain remis à son défaut, la garde le voit.

    /usr/bin/python3.12 tests/test_relations_ecrites.py          (quelques minutes : les 348 cas de référence)
"""
import base64
import copy
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from outils_gardes import regle_relation as RR  # noqa: E402
from outils_gardes import regle_tableau as RT  # noqa: E402
from outils_gardes import rejeu as RJ  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:700]}"))


def _fautes(t):
    """Les fautes d'un texte lu : [(sorte, texte autour)]."""
    t = t or ""
    out = [("relation fausse", t[max(0, i - 60):j + 15]) for i, j, _x in RR.fausses(t)]
    out += [("valeur non écrite", t[max(0, i - 70):j + 25]) for i, j, _x in RR.non_ecrites(t)]
    return out


def lire_reponse(r, ou, fautes):
    """Ce que l'œil lit d'une réponse (écran, infobulles, messages), jugé par la règle ; le nombre de textes lus."""
    n = 0
    for _ch, surface, t in RJ.lus(r):
        if surface not in ("écran", "infobulle", "message"):
            continue
        n += 1
        fautes += [(ou, surface, s, x) for s, x in _fautes(t)]
    return n


def fragments(v):
    """Les fragments HTML d'une réponse qui portent un tableau de calcul (« vtab »), hors l'état et les fichiers."""
    if isinstance(v, dict):
        for k, x in v.items():
            if k not in ("etat", "fichier", "carnet", "trace"):
                yield from fragments(x)
    elif isinstance(v, list):
        for x in v:
            yield from fragments(x)
    elif isinstance(v, str) and "vtab" in v and "<table" in v:
        yield v


def balayer(modules=None, tables=None):
    """(fautes, textes lus, cas) : la réponse de chaque pas de chaque cas de référence des modules. ``tables`` (un dict) :
    reçoit, par module, les titres des tableaux de calcul vus (« vus ») et les lignes décalées au téléphone
    (« decalees », la règle ``regle_tableau``) ; un même fragment n'est lu qu'une fois."""
    M = RJ.cas_reference()
    fautes, n, ncas, deja = [], 0, 0, set()
    for mod in sorted(M.CAS) if modules is None else modules:
        for cas in M.CAS.get(mod, []):
            _etat, _rep, reps = RJ.rejouer(mod, cas["pas"])
            ncas += 1
            for r in reps or []:
                if not isinstance(r, dict):
                    continue
                n += lire_reponse(r, f"{mod} · {cas['nom'][:60]}", fautes)
                for h in fragments(r) if tables is not None else ():
                    if h in deja:
                        continue
                    deja.add(h)
                    t = tables.setdefault(mod, {"vus": set(), "decalees": []})
                    t["vus"] |= {tuple(x for _f, x in tete) for tete, _corps in RT.tableaux(h)}
                    t["decalees"] += [(cas["nom"][:60], x) for x in RT.decalees(h)]
    return fautes, n, ncas


def note_lignes(cle, etat, sans_taux):
    """[(« p.N », ligne)] de la note PDF du module, avec ou sans les taux ; [] si elle est refusée."""
    import pymupdf  # noqa: E402 — la lecture d'un PDF par une suite (permis : pymupdf)
    f = RJ.req(cle, {"action": "telecharger", "etat": copy.deepcopy(etat), "quoi": "note_pdf",
                     "infos": dict(RJ.INFOS, sans_taux=sans_taux)})
    if not f.get("ok") or not (f.get("fichier") or {}).get("base64"):
        return []
    out = []
    with pymupdf.open(stream=base64.b64decode(f["fichier"]["base64"]), filetype="pdf") as doc:
        for i, p in enumerate(doc):
            for b in p.get_text("dict")["blocks"]:
                for ln in b.get("lines", []):
                    t = re.sub(r"\s+", " ", "".join(s["text"] for s in ln["spans"])).strip()
                    if t:
                        out.append((f"p.{i + 1}", t))
    return out


_FIN_NOTE = re.compile(r"sollicitant\s*:\s*[^=]{1,20}=\s*(?P<a>" + RR.NOMBRE + r")\s*(?P<u>\S+)?.{0,60}?résistant\s*:\s*"
                       r"(?P<rd>[^=]{1,20}?)\s*=\s*(?P<b>" + RR.NOMBRE + r")")


def fins_fausses(txt, rd):
    """La FIN du chapitre d'une vérification que le moteur dit TENUE (son Rd : ``rd``, « Nb,z,Rd ») dans une note A3
    (« sollicitant : NEd = 937,43 kN · résistant : Nb,z,Rd = 937,4 kN ») : l'Ed écrit doit être au plus le Rd écrit —
    sinon la fin se lit fausse (la forme de la note n'écrit pas « ≤ » : la règle générale ne la lit pas)."""
    return [m.group(0) for m in _FIN_NOTE.finditer(txt)
            if m.group("rd").strip() == rd and RR.valeur(m.group("a")) > RR.valeur(m.group("b"))]


_RECAP = re.compile(r"(?<![\d,])(?P<a>" + RR.NOMBRE + r") (?P<u>kN·m|kNm|kN|N/mm²|MPa|mm) (?P<b>" + RR.NOMBRE + r") (?P=u) "
                    r"[\d,]+ % OK\b")


def recaps_faux(txt):
    """Une ligne du RÉCAPITULATIF d'une note A3 avec les taux (« 937,43 kN 937,4 kN 100,0 % OK ») : sous « OK », l'Ed écrit
    est au plus le Rd écrit — sinon la case se lit fausse."""
    return [m.group(0) for m in _RECAP.finditer(txt) if RR.valeur(m.group("a")) > RR.valeur(m.group("b"))]


def provoque(cle, depart, pas_en_plus):
    """L'état et la réponse d'un cas de référence (``depart`` : le début de son nom) prolongé de ``pas_en_plus``."""
    M = RJ.cas_reference()
    cas = next(c for c in M.CAS[cle] if c["nom"].startswith(depart))
    etat, rep, _ = RJ.rejouer(cle, cas["pas"] + pas_en_plus)
    return etat, rep


# ====================================================================== 1. la règle
print("=== 1. La règle des relations écrites (tests/outils_gardes/regle_relation.py) ===")
_ecarts = [(t, [x[2] for x in RR.fausses(t)], att) for t, att in RR.CAS if [x[2] for x in RR.fausses(t)] != att]
chk(f"la règle lit chacun de ses {len(RR.CAS)} cas comme écrit (relation fausse ou non, forme exclue)", not _ecarts, _ecarts)
_ecarts = [(t, [x[2] for x in RR.non_ecrites(t)], att) for t, att in RR.CAS_NON_ECRITES
           if [x[2] for x in RR.non_ecrites(t)] != att]
chk(f"… et ses {len(RR.CAS_NON_ECRITES)} cas de valeur non écrite (« None » d'un langage ; un texte saisi entre « » reste)",
    not _ecarts, _ecarts)

_ecarts = [(h, RT.decalees(h), att) for h, att in RT.CAS if len(RT.decalees(h)) != att]
chk(f"la règle des tableaux lit chacun de ses {len(RT.CAS)} cas (une colonne cachée au téléphone l'est pour son titre ET ses "
    "cases ; « colspan » et « rowspan » comptés ; un tableau d'une autre charte n'est pas lu)", not _ecarts, _ecarts)

# ====================================================================== 4. les écrivains (avant le balayage : rapides)
print("\n=== 2. Les écrivains d'une relation ===")
from acier import ecriture as EC  # noqa: E402
from acier.formats import F  # noqa: E402
chk("acier.ecriture.decimales_ecart : 937,4403 à côté de l'Ed ÉCRIT 937,43 → deux décimales (« 937,44 ») ; 468,0174 à "
    "côté de 468,01 → « 468,02 » ; un Rd déjà départagé garde sa précision (1 834,99 à côté de 937,43 : une)",
    EC.decimales_ecart(937.4403, 937.43, 1, F) == 2 and F(468.0174, EC.decimales_ecart(468.0174, 468.01, 1, F)) == "468,02"
    and EC.decimales_ecart(1834.9858, 937.43, 1, F) == 1,
    (EC.decimales_ecart(937.4403, 937.43, 1, F), EC.decimales_ecart(468.0174, 468.01, 1, F)))
chk("acier.ecriture.relation : « ≤ » ou « > » selon les VALEURS, aux décimales qui la disent (21,91 > 20,4 : « 21,9 > 20,4 » ; "
    "20,43 > 20,4 : « 20,43 > 20,40 », jamais « 20,4 > 20,4 » ; 19,96 ≤ 20,4 : « ≤ » ; le signe « − »)",
    EC.relation(21.91, 20.4, 1) == (">", "21,9", "20,4") and EC.relation(20.43, 20.4, 1) == (">", "20,43", "20,40")
    and EC.relation(19.96, 20.4, 1)[0] == "≤" and EC.relation(-1.5, 2.0, 1) == ("≤", "\u22121,5", "2,0"),
    (EC.relation(21.91, 20.4, 1), EC.relation(20.43, 20.4, 1), EC.relation(-1.5, 2.0, 1)))
from api_web import fondation_grue as FG  # noqa: E402
_v = {"cle": "renfort.armatures_sup", "valeur": 203.4, "limite": 203.2, "unite": "mm²", "saisie": None}
_txt = f"néc. {FG._cote(_v, 'valeur')} > posé {FG._cote(_v, 'limite')} mm²"
chk(f"grue, deux côtés CALCULÉS sous une relation stricte : écrits aux décimales qui les départagent — « {_txt} » "
    "(avant : « néc. 203 > posé 203 mm² »)", not RR.fausses(_txt) and "203,4" in _txt and "203,2" in _txt, _txt)
_v2 = dict(_v, valeur=180.0)
chk("… et à la précision de leur unité quand elle les départage déjà (« 180 » / « 203 »)",
    FG._cote(_v2, "valeur") == "180" and FG._cote(_v2, "limite") == "203", (FG._cote(_v2, "valeur"), FG._cote(_v2, "limite")))
chk("grue : la cellule d'un contrôle du site (hors classeur) s'écrit « — », jamais « None » ; une cellule écrite reste",
    FG.cellule({"cellule": None}) == "—" and FG.cellule({}) == "—" and FG.cellule({"cellule": "G147"}) == "G147")
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import moteur as DCP, note as DCN  # noqa: E402


def _gauge(R):
    return [s for seg in DCN.segments_hypotheses(R) for s in (seg if isinstance(seg, tuple) else (seg,)) if "gauge p3" in s]


_R = DCP.compute(dict(gA_u=40))
_g = _gauge(_R)
chk("doubles cornières sur poteau, gauge insuffisant (gA = 40 : p3 = 88,6 < 102) : la page 1 écrit la relation du moteur, "
    "« gauge p3 88,6 mm < twP + 2·rP + dw = 102,0 mm » (avant « ≥ » écrit sans la lire)",
    _R.p_3 < _R.p3_congeP and any("88,6 mm < twP + 2·rP + dw = 102,0 mm" in s for s in _g)
    and not any(RR.fausses(s) for s in _g) and not any("≥" in s for s in _g), _g)
_R0 = DCP.compute({})
_g0 = _gauge(_R0)
chk("… et « ≥ » quand elle tient (la note neuve)", _R0.p_3 >= _R0.p3_congeP and any("≥" in s for s in _g0)
    and not any(RR.fausses(s) for s in _g0), _g0)
from acier.note_a3 import developpement as D  # noqa: E402


class _Verif:                     # une vérification du moteur : ce qu'une fin de chapitre lit
    def __init__(self, Ed, Rd, eta, ok, unit="-"):
        self.Ed, self.Rd, self.eta, self.ok, self.unit = Ed, Rd, eta, ok, unit


_f = D.fin(_Verif(2e9, 1.0, 2e9, False), "Σ ≤ 1", "Σ", "limite")
_cols = [D.colonnes(_f.ed), D.colonnes(_f.eta), D.colonnes(_f.rd)]
chk("gabarit A3 : un sollicitant HORS ÉCHELLE (la sentinelle 1e9 du moteur : une capacité nulle sollicitée) s'écrit « Σ = "
    "hors échelle », le taux « > 999 % » sans division — jamais « 2000000000 » ni « 2000000000/1 »",
    D.resultat_a3(_f.ed) == "hors échelle" and _cols[1][2] == "> 999 %" and "2000000000" not in repr(_cols)
    and D.HORS_ECHELLE <= 1e9, _cols)
_f1 = D.fin(_Verif(0.74, 1.0, 0.74, True), "Σ ≤ 1", "Σ", "limite")
chk("… un sollicitant calculé garde sa valeur (« Σ = 0,74 », « η = Ed/Rd »)", D.resultat_a3(_f1.ed).startswith("0,74"),
    D.resultat_a3(_f1.ed))

# ====================================================================== 3. les états provoqués (écran et note)
print("\n=== 3. Un Ed SAISI entre le Rd arrondi et le Rd calculé : l'écran et la note (avec et sans les taux) ===")
PROVOQUES = (            # (module, cas de départ, champ, saisie, écran attendu, note attendue, le Rd de la vérification tenue)
    ("profil", "poteau-poutre en efforts imposés", ["efforts", "elu", "N"], "937,43",
     ["N Ed 937,43 ≤ N b,z,Rd 937,44 kN"], ["937,43/937,44"], "Nb,z,Rd"),
    ("profil", "poteau-poutre en efforts imposés", ["efforts", "elu", "My"], "151,003",
     ["M y,Ed 151,003 ≤ M c,y,Rd 151,005 kN·m"], ["151,003/151,005"], "Mc,y,Rd"),
    ("assemblages", "plat_ame_poteau : neuf", ["v", "V_Ed"], "468,01", ["468,01 kN 468,02 kN"], ["468,01/468,02"], "VRd,g"),
)
for cle, depart, chemin, val, ecran_attendu, note_attendue, rd_tenu in PROVOQUES:
    etat, rep = provoque(cle, depart, [{"action": "modifier", "chemin": chemin, "valeur": val}])
    fautes, ou = [], f"{cle} · {'/'.join(chemin)} = {val}"
    n = lire_reponse(rep or {}, ou, fautes)
    vus = " ".join(t for _c, s, t in RJ.lus(rep or {}) if s == "écran")
    chk(f"{ou} — ÉCRAN : {n} textes lus, aucune relation que ses nombres contredisent ; « {' » et « '.join(ecran_attendu)} » écrits",
        bool(rep and rep.get("ok")) and n > 20 and not fautes and all(a in vus for a in ecran_attendu), fautes[:4] or ecran_attendu)
    for sans in (False, True):
        lignes = note_lignes(cle, etat, sans)
        f_note = [(p, s, x) for p, t in lignes for s, x in _fautes(t)]
        txt = " ".join(t for _p, t in lignes)
        f_note += [("fin", "fin de chapitre fausse", x) for x in fins_fausses(txt, rd_tenu)]
        f_note += [("récapitulatif", "case Ed au-dessus de sa case Rd sous « OK »", x) for x in recaps_faux(txt)]
        attendu = [] if sans else note_attendue
        chk(f"{ou} — NOTE {'SANS' if sans else 'AVEC'} les taux : {len(lignes)} lignes lues, aucune relation fausse, le Rd "
            "écrit aux décimales qui disent la relation du moteur" + (f" (« {' », « '.join(attendu)} »)" if attendu else ""),
            len(lignes) > 50 and not f_note and all(a in txt for a in attendu), f_note[:4] or attendu)

# ====================================================================== 2. le balayage de l'écran
print("\n=== 4. Les cas de référence des 20 modules : la réponse de chaque pas ===")
t0 = time.time()
TABLES = {}
FAUTES, N, NCAS = balayer(tables=TABLES)
print(f"   {N} textes lus ({NCAS} cas de référence) en {time.time() - t0:.0f} s")
chk("aucune relation écrite entre deux nombres que ces nombres contredisent, aucune valeur non écrite (« None »…), "
    "à l'écran de chaque pas de chaque cas de référence des 20 modules", NCAS > 300 and N > 20000 and not FAUTES, FAUTES[:10])
_vus = {k: len(v["vus"]) for k, v in sorted(TABLES.items())}
print(f"   tableaux de calcul, par module (jeux de titres différents) : {_vus}")
_dec = [(k, *x) for k, v in sorted(TABLES.items()) for x in v["decalees"]]
chk(f"au téléphone, chaque case d'un tableau de calcul se lit sous le titre de SA colonne ({sum(_vus.values())} tableaux "
    f"différents, {len(_vus)} modules)", len(_vus) >= 15 and _vus.get("sol", 0) >= 4 and not _dec, (_dec[:4], _vus))

# ====================================================================== 5. témoins de mutation
print("\n=== 5. Témoins de mutation : chaque écrivain remis à son défaut, la garde le voit ===")
from api_web import assemblages_pied as AP  # noqa: E402
from api_web import profil_mots as PM  # noqa: E402

_vrai = AP._pression
AP._pression = lambda pmax, fjd: f"p max = {F(pmax, 2)} MPa ≤ fjd = {F(fjd, 1)} MPa"          # « ≤ » en dur
try:
    f_, _n, _c = balayer(("assemblages",))
finally:
    AP._pression = _vrai
# (26/12/2026, réunion de l'étape 5 — la suite SUIT : l'écran écrit la ligne remise en dur avec ses écritures à lui (E3) — « f jd »,
#  l'indice à sa place, et « N/mm² » ; la garde la voit toujours, c'est sa citation qui a changé d'écriture)
chk("témoin — « p max ≤ fjd » remis en dur au pied de poteau : la garde le voit (« 21,91 N/mm² ≤ f jd = 20,4 N/mm² »)",
    any(re.search(r"21,91 N/mm² ≤ f ?jd = 20,4 N/mm²", x) for _o, _s, _k, x in f_), f_[:2])
_vrai = PM.rd
PM.rd = lambda v: PM.r1(v["limite"])                                                         # le départage retiré
try:
    _e, rep = provoque("profil", "poteau-poutre en efforts imposés",
                       [{"action": "modifier", "chemin": ["efforts", "elu", "N"], "valeur": "937,43"}])
    f_ = []
    lire_reponse(rep or {}, "profil (mutation)", f_)
finally:
    PM.rd = _vrai
chk("témoin — le départage du Rd retiré à l'écran du choix de profilé : la garde le voit (« 937,43 ≤ … 937,4 »)",
    any("937,4 " in x or x.rstrip().endswith("937,4") for _o, _s, _k, x in f_), f_[:2])
_vrai = D.departager
D.departager = lambda dev: None                                                              # la note sans départage
try:
    _avec = " ".join(t for _p, t in note_lignes("profil", _e, False))
    _sans = " ".join(t for _p, t in note_lignes("profil", _e, True))
finally:
    D.departager = _vrai
chk("témoin — le départage du Rd retiré dans la note du choix de profilé : la garde le voit (avec les taux, le "
    "récapitulatif « 937,43 kN 937,4 kN 100,0 % OK » ; sans les taux, la fin « sollicitant : NEd = 937,43 kN · résistant : "
    "Nb,z,Rd = 937,4 kN »)", bool(recaps_faux(_avec)) and bool(fins_fausses(_sans, "Nb,z,Rd")),
    (recaps_faux(_avec)[:2], fins_fausses(_sans, "Nb,z,Rd")[:2]))
_vrai = FG.cellule
FG.cellule = lambda c: str(c.get("cellule"))                                                  # « None » rendu
try:
    f_, _n, _c = balayer(("fondation_grue",))
finally:
    FG.cellule = _vrai
chk("témoin — la cellule « None » rendue à l'écran de la grue : la garde la voit",
    any(k == "valeur non écrite" for _o, _s, k, _x in f_), f_[:2])
_vrai = FG.decimales_relation
FG.decimales_relation = lambda a, b, nd: nd                                                   # le départage retiré
try:
    _txt = f"néc. {FG._cote(_v, 'valeur')} > posé {FG._cote(_v, 'limite')} mm²"
finally:
    FG.decimales_relation = _vrai
chk(f"témoin — le départage de la grue retiré : « {_txt} », la règle la voit fausse", bool(RR.fausses(_txt)), _txt)

from api_web import sol as SOL  # noqa: E402
_vrai = SOL.SR._vtab
SOL.SR._vtab = lambda entetes, lignes, gov=-1: _vrai(entetes, lignes, gov).replace('<th class="fo">', '<th class="">')  # avant
try:
    _t = {}
    balayer(("sol",), tables=_t)
finally:
    SOL.SR._vtab = _vrai
chk("témoin — l'en-tête du sol rendu sans la classe de ses cases : la garde voit les valeurs glisser d'une colonne "
    "(« k [kN/m³] » au-dessus de k en MN/m³)", any("k [kN/m³]" in x for _c, x in _t.get("sol", {}).get("decalees", ())),
    _t.get("sol", {}).get("decalees", ())[:2])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
