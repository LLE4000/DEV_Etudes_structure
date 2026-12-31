# -*- coding: utf-8 -*-
"""Les NOTES PDF nées sur ``api_web/note_planches.py`` (31/12/2026) — flambement, rigidité du sol, enrobage, tableau des armatures,
catalogue des profilés, données béton —, UNE suite pour les six. Chaque module donne ses notes d'essai, bâties par les fonctions de
l'écran (la neuve, la riche du relevé du paquet, ses cas limites, vingt éléments), et ce que CHAQUE planche doit porter :

- PARITÉ avec le moteur et l'écran, planche par planche, dans le texte du PDF (pdftotext) : le résultat de chaque formule, les lignes
  des tableaux, les taux, les avertissements en toutes lettres ; la garde (une ligne par planche, sa page), le récapitulatif ;
- une CONSULTATION (tout, sauf le flambement et une section d'armatures à atteindre) n'a ni verdict ni « % » ;
- rien ne sort de la page ; les refus, l'identification et le nom du fichier par le routeur ;
- COMME DANS LE NAVIGATEUR (tests/note_cas_outils.py) : la même note, avec les seuls fichiers et polices du paquet, sans numpy ;
- MUTATIONS : chacune fait rougir la parité.

La taille des textes des dessins, les textes cachés et les nombres se jugent sur le corpus (tests/outils_notes).

    /usr/bin/python3.12 tests/test_notes_planches.py [clé du module…]
"""
import base64
import copy
import json
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import pymupdf

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RACINE, os.path.join(RACINE, "tests"), os.path.join(RACINE, "site", "web")]

import constantes_site as K  # noqa: E402
import mutations as MU  # noqa: E402
import note_cas_outils as O  # noqa: E402
from acier.flambement import moteur as MF  # noqa: E402
from acier.flambement import section as SE  # noqa: E402
from acier.profiles import consultation as CO  # noqa: E402
from acier.profiles import familles as FA  # noqa: E402
from api_web import armatures as A  # noqa: E402
from api_web import catalogue as CT  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import donnees_beton as D  # noqa: E402
from api_web import enrobage as E  # noqa: E402
from api_web import flambement as F  # noqa: E402
from api_web import note_armatures, note_catalogue, note_donnees_beton, note_enrobage, note_flambement, note_sol  # noqa: E402
from api_web import note_planches as NP  # noqa: E402
from api_web import routeur as R  # noqa: E402
from api_web import sol as S  # noqa: E402
from api_web import sol_mots as SM  # noqa: E402
from api_web import sol_resultat as SR  # noqa: E402
from beton.armatures import moteur as MA  # noqa: E402
from beton.armatures import tableau as T  # noqa: E402
from beton.donnees import ancrages as AN  # noqa: E402
from beton.donnees import consultation as KB  # noqa: E402
from beton.enrobage import donnees as ED  # noqa: E402
from beton.enrobage import moteur as ME  # noqa: E402

OK, KO = [], []
SEULS = sys.argv[1:]


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "FAUX ") + nom + ("" if cond else f"  |  {str(info)[:500]}"))


def plat(t: str) -> str:
    """Un texte sans blancs ni points médians, sans parenthèses, indices ni exposants composés : le PDF les pose à part, ou les dessine."""
    return re.sub(r"[\s_{}()·]+", "", t).translate(str.maketrans("²³⁴⁶", "2346"))


# ---------------------------------------------------------------- les notes d'essai, par les fonctions de l'écran
LONG = "Élément de rive du niveau +2, façade nord, entre les axes B, C"        # (soixante lettres)
INFOS = {"nom": "Semelles « R+1 » & poteaux", "chantier": "Résidence d'été — bât. n° 3", "indice": "C", "date": "03/04/2026"}


def bati(M, *elements):
    """Une note : chaque élément, ses saisies (chemin « a.b », valeur) — « @ » : un choix du sélecteur."""
    etat = M.nouvel_etat()
    for i, chs in enumerate(elements):
        if i:
            M.gerer_elements(etat, "ajouter")
        for ch, v in chs:
            refus = M.choisir_section(etat, *v) if ch == "@" else M.modifier(etat, ch.split("."), v)
            assert refus is None, (M.__name__, ch, v, refus)
    return dict(etat, actif=0)


def vingt(M, liste, riche):
    els = riche[liste]
    return M.normaliser(dict(riche, actif=0, **{liste: [dict(copy.deepcopy(els[i % len(els)]), nom=f"N° {i + 1}") for i in range(20)]}))


def riche(cle):
    ns: dict = {}
    exec(K.NOTES_RELEVE[cle], ns)
    return ns["etat"]


def _sans_module():
    e = S.nouvel_etat()
    for j in range(3):
        assert S.modifier(e, ["sondages", "0", "couches", str(j), "M"], 0) is None
    return e


# un profilé de CHAQUE famille du catalogue : le premier de la liste ; les reconstitués, à leurs dimensions d'ouverture
FAMILLES = [f for f, d in FA.FAMILLES.items() if not d.get("non_standard")]
RECONSTITUES = [f for f, d in FA.FAMILLES.items() if d.get("non_standard")]


def catalogue_entier():
    etat = CT.nouvel_etat()
    neuve = etat["recherches"][0]
    un = lambda **ch: dict(copy.deepcopy(neuve), courants=False, **ch)                       # noqa: E731
    recherches = [un(nom=f, familles=[f]) for f in FAMILLES] + [un(nom=f, familles=[], persos=[{"famille": f, "dims": CO.dims_defaut(f)}]) for f in RECONSTITUES]
    return CT.normaliser(dict(etat, recherches=recherches, actif=0))


ANCRAGES = {"version": 1, "titre": "Exemple", "etat": "—", "aide": "", "tableaux": [
    {"cle": "forme_a", "titre": "Forme A", "grandeur": "l_x", "unite": "Ø", "source": "essai", "conditions": ["condition de forme"],
     "colonnes": {"titre": "Ø", "unite": "mm", "valeurs": [1, 2, 3]},
     "lignes": [{"libelle": "ligne un", "valeurs": [111, None, 333]}, {"libelle": "ligne deux", "valeurs": [444, 555, 666]}], "notes": ["une note"]}]}


# ---------------------------------------------------------------- ce que chaque planche doit porter : [(titre, [textes])] par élément
def _fx(lignes):
    """Le résultat de chaque formule de l'écran ; un recoupement (« redit ») n'est pas repris ; d'un résultat à indice, son nombre."""
    return ["= " * ("_" not in li["res"]) + li["res"].rpartition("_plaque × ")[2] for li in lignes if not li.get("redit")]


def _des(groupes):
    return [x for _titre, lignes, *_n in groupes for x in _fx(lignes)]


def dit_flambement(b, _i):
    r = F._calculer(b)
    titre = f"{b['nom']} — {F._nom(r['profil'])} · {r['nuance']} · L = {F._L(b['L'])} m"
    fiche = [f"{v} {u}" for s, v, u in F._fiche(SE.profil(b["profil"]), r) if s not in note_flambement.CALCULEES]
    if r["statut"] == MF.IMPOSSIBLE:
        return [(titre, ["NON CALCULÉ", r["motif"], *fiche])]
    lignes = [F._classe_lignes(r)] + [F._axe_lignes(r, a) for a in "yz"] + ([F._torsion_lignes(r)] if r["torsion"] else [])
    taux = {v["cle"]: f"{C.fr(C.pct(v['taux'], 1), 1)} %" for v in r["verifications"]}
    return [(titre, [NP.ETATS[C.niveau(r["taux_max"])].upper(), f"η max {C.fr(C.pct(r['taux_max'], 1), 1)} %", *taux.values(), *fiche, F.NOUVEAU, *r["avertissements"][1:],
                     f"Non vérifiés : {F.non_verifies(r)}"] + [x for li in lignes for x in _fx(li[:-1])])]


def _table_feu(t, r):
    if t in ED.TYPES_VARIANTES:
        return [f"{r} " + " ".join(f"{b} / {a}" for b, a in (ED.FEU_POUTRE if t == "Poutre" else ED.FEU_POTEAU)[r])]
    return [" ".join(str((ED.FEU_DALLE if t == "Dalle" else ED.FEU_VOILE)[x]) for x in ED.R_LEVELS)]


def _durabilite(res):
    d = res["durabilite"]
    return [f"{d['classe_structurale']} " + " ".join(str(x) for x in ED.C_MIN_DUR[d["classe_structurale"]]), *_fx(E.calcul_dur(res)[1])]


def dit_enrobage(e, _i):
    res = ME.calculer(e)
    f = res["feu"]
    feu = [*_table_feu(e["type"], f["r"]), *_fx(E.calcul_feu(res)[1])] if f else []
    return [(f"{e['nom']} — {e['type']} · {e['classe_expo']}" + (f" · {f['r']}" if f else ""),
             [f"Enrobage {C.nb(res['c_nom'], 1)} mm", f"Exposition {e['classe_expo']}", *_durabilite(res), *feu, " = ".join(E.calcul_retenu(res)[1][0]["parts"]),
              *(f["source"] if a["code"] == "source_feu" else a["message"] for a in res["avertissements"])])]


def recap_enrobage(etat):
    rs = [ME.calculer(e) for e in etat["elements"]]
    return [f"{e['nom']} {e['type']} {e['classe_expo']} {e['classe_struct']} Ø{e['diam_barre']} Ø{e['diam_etrier']} {C.nb(r['c_nom_dur'], 1)} "
            + (f"{r['feu']['r']} {'—' if r['feu']['sans_valeur'] else C.nb(r['c_nom_feu'], 1)}" if r["feu"] else "— —") + f" {C.nb(r['c_nom'], 1)}"
            for e, r in zip(etat["elements"], rs)]


TABLEAU = [f"{li['d']} " + " ".join([*(C.fr(v, 0) for v in li["barres_arrondi"]), li["masse_txt"], *(C.fr(v, 0) for v in li["fixes_arrondi"])]) for li in T.tableau()["lignes"]]


def dit_armatures(r, _i):
    res = MA.calculer(r)
    x, req = res["disposition"], res["besoin"]["As_req"]
    As = f"{A._As(x, req)} {x['unite']}"
    besoin = [f"A_s = {As} {'≥' if x['suffit'] else '<'} A_s,req = {A._req(req)} {x['unite']}", A._pct_txt(x["taux"]), NP.ETATS[C.niveau(x["taux"])].upper()] if req > 0 else [f"A_s · {x['nom']} {As}"]
    return [(f"{r['nom']} — {x['nom']}", [*besoin, *TABLEAU, *_des(A.detail(res, x)[:2]), *(a["message"] for a in res["avertissements"] if a["code"] != "insuffisante")])]


def dit_catalogue(r, _i):
    v = CT._vue(r)
    p, out = v["p"], []
    if p:
        # (la note tait le centre de gravité, 0 ; 0, d'une section symétrique, et la rotation de ses axes principaux, qui sont y et z)
        tues = (("yc", "zc") if round(p["yc"], 6) == round(p["zc"], 6) == 0 else ()) + (() if p["famille"] in ("L", "LI") else ("alpha_deg",))
        dites = [f"{val} {u}".strip() for _g, props in CO.fiche(p) for c, _l, val, u, _a in props if c not in tues]
        out.append((f"{r['nom']} — {CT._nom_titre(p['nom'])}", [*dites, *(t for t, _g in CT.avertissements(p)), FA.FAMILLES[p["famille"]]["libelle"]]))
    if len(v["comp"]) > 1:
        out.append((f"{r['nom']} — Comparaison", [" ".join(vals) for _c, _e, vals in CO.comparaison(v["comp"], CO.colonnes_comparaison(v["cols"]))]))
    return out


def dit_donnees(c, _i):
    titre, rub = f"{c['nom']} — {D._resume_court(c)}", c["rubrique"]
    if rub in ("classes", "aciers"):
        lignes, cols = (KB.classes(), KB.COLONNES_CLASSES) if rub == "classes" else (KB.aciers(), KB.COLONNES_ACIERS)
        x = next(li for li in lignes if li["nom"] == (c["classes"]["beton"] if rub == "classes" else f"B{c['aciers']['fyk']}"))
        return [(titre, [" ".join([li["nom"], *(C.fr(li[k], d) for k, _s, _n, _u, d, _g in cols)]) for li in lignes] + _des((D.formules_classe if rub == "classes" else D.formules_acier)(x)))]
    if rub == "armatures":
        return [(titre, TABLEAU + _des(D.formules_barre(next(li for li in T.tableau()["lignes"] if li["d"] == c["armatures"]["d"]))))]
    if rub == "ancrages":
        t = D._tableau_ancrage(c, D._ancrages())
        return [(titre, [" ".join([li["libelle"], *("—" if v is None else C.nb(v, 3) for v in li["valeurs"])]) for li in t["lignes"]] + [t["source"], *t["conditions"], *t["notes"]])] if t else []
    if c["enrobages"]["tableau"] == "feu":
        return [(titre, [x for t in ("Dalle", "Voile", "Poutre", "Poteau") for r in (ED.R_LEVELS if t in ED.TYPES_VARIANTES else ("R30",)) if t != "Poteau" or r in ED.FEU_POTEAU
                         for x in _table_feu(t, r)] + [ED.CAPTION_FEU])]
    return [(titre, _durabilite(ME.calculer(D._element_enrobage(c))) + list(ED.EXPOSITION_INFO[c["enrobages"]["classe_expo"]]))]


GROUPES = {"rapide": SR.groupes_rapide, "theories": SR.groupes_theories, "abaque": lambda x: SR.groupes_abaque(x)[:1], "plat": SR.groupes_plat}
TITRES = {"rapide": "k = q / w", "theories": "Théories comparées", "abaque": "Abaque des sols"}


def dit_sol(f, _i):
    c = S.calculer(f)
    if "res" not in c:
        x, nd = c["x"], 0 if c["mode"] == "plat" else 2
        titre = TITRES.get(c["mode"]) or f"Plat {C.nb(x['B'])} × {C.nb(x['L'])} mm sur béton"
        lignes = [f"{y['type']} {C.fr(y['gamma'], 1)}" for y in x["lignes"]] + [f"{C.fr(y['k_bas'], 1)} – {C.fr(y['k_haut'], 1)}" for y in x["lignes"]] if c["mode"] == "abaque" else []
        return [(f"{f['nom']} — {titre}", _des(GROUPES[c["mode"]](x)) + ([f"k = {SM._plage(*c['k'], nd)} MN/m³"] if c["k"] else []) + lignes)]
    res = c["res"]
    p, env = res["parametres"], res["enveloppe"]
    messages = [t for g in c["graves"] for t, _grave in g["messages"]]
    k = [f"k = {SM._plage(env['k_min'], env['k_max'])} MN/m³", f"{SM._plage(env['k_min'] * 1000, env['k_max'] * 1000, 0)} kN/m³"] if env else ["Calcul impossible"]
    par = [f"{x['nom']} {SM._prof(r['D'])}" if x["k_haut"] > 0 else f"{x['nom']} —" for x, r in zip(res["scia"], res["resultats"])] if len(res["resultats"]) > 1 else []
    zones = [f"{z['libelle']} {SM._plage(z['k_bas'], z['k_haut'])} {SM._plage(z['k_bas'] * 1000, z['k_haut'] * 1000, 0)}" for z in res["zonage"] if z["k_haut"] > 0] if par else []
    out = [(f"{f['nom']} — Semelle {C.nb(p['B'])} × {C.nb(p['L'])} m", [*k, *par, *zones, *(C.en_texte(t) for t in messages)])]
    for r in res["resultats"]:
        if not r["detail"].get("tranches"):
            continue
        positions = [f"{lab} {w} {mn} {kn}" for _c, lab, w, kn, mn in SR.positions(r)]
        if not par:
            out[0][1].extend(positions)
        groupes = SR.groupes_sondage(r, p)                    # (une seule borne des modules : l'encadrement redirait le tassement)
        out.append((f"{f['nom']} — Sondage {r['nom']}", [*_des(groupes[:2] if len(groupes) == 3 else groupes), *(" ".join(t[:6]) for t in SR.tranches(f, r)), *(positions if par else [])]))
        if f["sondages"][r["index"]]["points"]:
            out.append((f"{f['nom']} — Essai {r['nom']}", ["Courbes de l'essai"]))
    return out


# un pourcentage qui n'est pas un taux : le critère d'arrêt du sol, ce que ses phrases disent du tassement ; le taux d'une section à atteindre
def _permis_sol(etat):
    rs = [(f["position"], c["res"]) for f in etat["fondations"] for c in [S.calculer(f)] if "res" in c]
    dits = " ".join(SR._lecture_tassement(res, pos) for pos, res in rs if res["enveloppe"])
    return {"20 %"} | {f"{res['parametres']['critere_pct']} %" for _pos, res in rs} | set(re.findall(r"[\d,]+ %", O.norm(C.en_texte(dits))))


def _taux_armatures(etat):
    return {O.norm(A._pct_txt(MA.calculer(r)["disposition"]["taux"])) for r in etat["reperes"] if (r["As_req"] or 0) > 0}


Module = type("Module", (), {"__init__": lambda self, **ch: self.__dict__.update(ch)})
MODULES = {
    "flambement": Module(ecran=F, note=note_flambement, liste="barres", dit=dit_flambement, verdict=True, titre="Note de calcul — Flambement", rien="aucune barre", etats=lambda x: {
        "un HEB, un UPN maintenu": bati(F, [("profil", "HEB 200")], [("profil", "UPN 200"), ("axes.z.maintiens", "2")]),
        "un nom de soixante lettres, 12,5 MN en S460": bati(F, [("nom", LONG), ("profil", "IPE 400"), ("nuance", "S460"), ("N", "12500,125"), ("L", "14,055")])}),
    "sol": Module(ecran=S, note=note_sol, liste="fondations", dit=dit_sol, permis=_permis_sol, titre="Note de calcul — Rigidité du sol", rien="aucune fondation", etats=lambda x: {
        "un profil trop court, un nom de soixante lettres": bati(S, [("B", "6"), ("L", "17"), ("nom", LONG), ("sondages.0.couches.2.-", 1)]),
        "aucun module": _sans_module(), "une pression nette nulle": bati(S, [("q", "10")]),
        "trois sondages, dont un incomplet, une nappe": bati(S, [("sondages.+", 1), ("sondages.+", 1), ("sondages.1.couches.1.M", 0), ("sondages.2.couches.1.M", 25), ("nappe_active", True), ("position", "angle")]),
        "un essai q_c sans f_s": S._etat_qc_seul(rempli=True), "des cotes d'altitude": S._etat_cote(), "de la tourbe": S._etat_fs("tourbe", rempli=True)}),
    "enrobage": Module(ecran=E, note=note_enrobage, liste="elements", dit=dit_enrobage, recap=recap_enrobage, titre="Note de calcul — Enrobage", rien="aucun élément", etats=lambda x: {
        "un poteau R240, une dalle, un voile": bati(
            E, [("nom", "Poteau R240"), ("type", "Poteau"), ("feu", True), ("r", "R240"), ("classe_expo", "XC1")],
            [("nom", "Dalle parking"), ("type", "Dalle"), ("feu", True), ("r", "R60"), ("classe_expo", "XD3/XS3"), ("classe_struct", "S5"), ("diam_barre", 12)],
            [("nom", LONG), ("type", "Voile"), ("feu", True), ("r", "R120"), ("classe_expo", "XC2/XC3"), ("diam_barre", 10), ("delta_dev", 5)])}),
    "armatures": Module(ecran=A, note=note_armatures, liste="reperes", dit=dit_armatures, verdict=lambda e: any(r["As_req"] for r in e["reperes"]), permis=_taux_armatures,
                        titre="Note de calcul — Tableau des armatures", rien="aucun repère", etats=lambda x: {
        "douze Ø40 sans besoin": bati(A, [("nom", LONG), ("mode", "barres"), ("As_req", 0), ("d", 40), ("n", 12)]),
        "une nappe serrée": bati(A, [("mode", "nappe"), ("As_req", 12000), ("d", 40), ("espacement", "libre"), ("e_libre", "5")])}),
    "catalogue": Module(ecran=CT, note=note_catalogue, liste="recherches", dit=dit_catalogue, titre="Catalogue des profilés", rien="aucun profilé", etats=lambda x: {
        "un profilé de chaque famille": catalogue_entier(),
        "cinq profilés comparés": bati(CT, [("familles.toutes", "1"), ("courants", "0"), ("fiche", "SHS 100x100x3 (froid)")]
                                       + [("@", ("compare", n)) for n in ("IPE 300", "HEA 260", "HEB 240", "SHS 100x100x3 (froid)", "L 100x65x7")])}),
    "donnees_beton": Module(ecran=D, note=note_donnees_beton, liste="consultations", dit=dit_donnees, titre="Données béton", rien="aucune valeur", etats=lambda x: {
        "les ancrages d'un fichier rempli": dict(bati(D, [("rubrique", "ancrages")]), exemple=True),
        "chaque classe d'exposition": bati(D, *([("rubrique", "enrobages"), ("enrobages.classe_expo", x)] for x in ED.EXPOSITION_INFO))}),
}


# ---------------------------------------------------------------- la note lue
def ecarts(m, etat, octets, dit=None):
    """Ce qui manque, ou ce qui n'a rien à y faire, dans le PDF d'une note."""
    brut = O.pages(octets, brut=True)
    tx = [plat(t) for t in brut]
    n_garde = next(i for i, t in enumerate(tx) if "indiceC" in t)
    garde, debuts, out = "".join(tx[:n_garde]), [], []
    planches = [(plat(t), textes) for i, e in enumerate(etat[m.liste]) for t, textes in m.dit(e, i)] if dit is None else dit
    for titre, _textes in planches:
        i = next((i for i in range(debuts[-1] + 1 if debuts else n_garde, len(tx)) if titre in tx[i] and titre + "suite" not in tx[i]), None)
        if i is None:
            return out + [f"planche absente : {titre}"]
        debuts.append(i)
    for (titre, textes), debut, fin in zip(planches, debuts, debuts[1:] + [len(tx)]):
        t = "".join(tx[debut:fin])
        out += [f"{titre} : « {x} » absent" for x in textes if plat(x) not in t]
        if any(titre + "suite" not in x for x in tx[debut + 1:fin]):
            out.append(f"{titre} : une page de suite ne le dit pas")
        if titre not in garde or f"page{debut + 1}" not in garde:
            out.append(f"garde : « {titre} », page {debut + 1}")
    if getattr(m, "recap", None) and len(etat[m.liste]) > 1:
        t = "".join(tx[n_garde:debuts[0]])
        out += [f"récapitulatif : « {x} » absent" for x in m.recap(etat) if plat(x) not in t]
    verdict, tout = getattr(m, "verdict", False), "".join(tx)
    if not (verdict(etat) if callable(verdict) else verdict):
        out += [f"« {x} » : un verdict" for x in ("VÉRIFIÉ", "Vérifié", "CONFORME", "Conforme", "ηmax", "η=") if x in tout]
    if verdict is not True:
        out += [f"« {x} » : un pourcentage" for x in sorted(set(re.findall(r"[\d,]+ ?%", " ".join(O.norm(t) for t in brut))) - getattr(m, "permis", lambda _e: set())(etat))]
    return out


def controler(cle, m):
    x = riche(cle)
    etats = {"la note neuve": m.ecran.nouvel_etat(), "la note riche": x, **m.etats(x), "vingt éléments": vingt(m.ecran, m.liste, x)}
    vrai = AN.CHEMIN
    with tempfile.TemporaryDirectory() as tmp:
        exemple = os.path.join(tmp, "a.json")
        with open(exemple, "w", encoding="utf-8") as fh:
            json.dump(ANCRAGES, fh, ensure_ascii=False)
        for nom, etat in etats.items():
            AN.CHEMIN = exemple if etat.pop("exemple", False) else vrai
            try:
                octets = m.note.pdf(copy.deepcopy(etat), INFOS)
                faux = ecarts(m, etat, octets)
            finally:
                AN.CHEMIN = vrai
            doc = pymupdf.open(stream=octets)
            faux += [f"page {i + 1}, dans la marge : {w[4]}" for i, p in enumerate(doc) for w in p.get_text("words")
                     if w[0] < 14 or w[1] < 14 or w[2] > p.rect.width - 14 or w[3] > p.rect.height - 14]
            chk(f"{cle} · {nom} ({doc.page_count} pages) : la garde et chaque planche portent ce que dit l'écran ; rien dans la marge", not faux, (len(faux), faux[:4]))
            if nom == "la note riche":
                m.riche, m.pages = etat, O.pages(octets, brut=True)


CHOISIS = {k: m for k, m in MODULES.items() if not SEULS or k in SEULS}
for cle, m in CHOISIS.items():
    controler(cle, m)
    # le routeur : la note entière, au nom de la note du site ; les refus
    rep = json.loads(R.traiter(json.dumps({"module": cle, "action": "telecharger", "etat": m.riche, "quoi": "note_pdf", "infos": INFOS})))
    g = re.sub(r"\s", "", m.pages[0])
    try:
        refus = str(m.note.pdf({**m.ecran.nouvel_etat(), m.liste: []}, INFOS)[:5])
    except ValueError as e:
        refus = str(e)
    chk(f"{cle} : le routeur rend la même note sous le nom de la note du site ; sa garde dit le chantier, la note, la date, l'indice et « {m.titre} » ; "
        "une note sans élément est refusée en clair ; un autre fichier demandé : None",
        rep.get("ok") and rep["fichier"]["nom"] == C.nom_fichier(f"Note de calcul - {INFOS['nom']}", "pdf") and O.pages(base64.b64decode(rep["fichier"]["base64"]), brut=True) == m.pages
        and all(re.sub(r"\s", "", x) in g for x in (INFOS["chantier"], INFOS["nom"], INFOS["date"], "INDICEC", m.titre))
        and refus == f"La note n'a {m.rien} : rien à imprimer." and m.ecran.telecharger(m.riche, "autre", INFOS) is None, (rep.get("erreur"), refus, g[:200]))

# ---------------------------------------------------------------- les erreurs volontaires : (module, note, fonction, avant, après)
COURT = MODULES["sol"].etats(None)["un profil trop court, un nom de soixante lettres"]
for nom, cle, fonction, ancien, nouveau, etat in (
        ("la torsion écrite avec les formules de l'axe z", "flambement", "_verifs", "F._torsion_lignes(r)", "F._axe_lignes(r, 'z')", None),
        ("le taux de la section pour le taux maximal", "flambement", "_planche", "η max {_pct(r['taux_max'])}", "η max {_pct(_taux(r, 'section'))}", None),
        ("le refus d'un profilé trop épais tu", "flambement", "_planche", 'RI.auto(r["motif"])', '"Calcul impossible."', None),
        ("les tranches d'un sondage : une colonne en moins", "sol", "_sondage", "for x in t[1:6]", "for x in t[1:5]", None),
        ("ce qui met k en doute tu", "sol", "_reponse", 'c["graves"]', "()", COURT),
        ("les deux unités de k échangées dans les zones", "sol", "_zones", "(mn, kn))]", "(kn, mn))]", None),
        ("l'enrobage de la durabilité pour l'enrobage retenu", "enrobage", "_planche", "C.nb(res['c_nom'], 1)", "C.nb(res['c_nom_dur'], 1)", None),
        ("le récapitulatif : le feu pris sur la durabilité", "enrobage", "_recapitulatif", 'C.nb(r["c_nom_feu"], 1)', 'C.nb(r["c_nom_dur"], 1)', None),
        ("les formules de la disposition tues", "armatures", "_planche", "A.detail(res, x)[:2]", "A.detail(res, x)[:1]", None),
        ("la masse d'une barre à la place de sa section", "armatures", "tableau", 'li["barres_arrondi"]', '[li["masse"]] + li["barres_arrondi"][1:]', None),
        ("le dernier profilé comparé perdu", "catalogue", "_comparaison", "for x in vals]", "for x in vals[:-1] + ['—']]", None),
        ("les propriétés sans formule tues", "catalogue", "_proprietes", "if titre in SANS_FORMULE:", "if False:", None),
        ("la dernière ligne d'un tableau perdue", "donnees_beton", "_table", "for li in lignes])]}", "for li in lignes[:-1]])]}", None),
        ("la ligne du tableau de durabilité d'une autre classe", "donnees_beton", "_durabilite", "NE.durabilite(res)", 'dict(NE.durabilite(res), items=[("saut",)])', None)):
    if cle in CHOISIS:
        m = MODULES[cle]
        etat = etat or m.riche
        with MU.muter(m.note, fonction, ancien, nouveau):
            octets = m.note.pdf(copy.deepcopy(etat), INFOS)
        chk(f"mutation « {nom} » : la parité rougit", ecarts(m, etat, octets) != [])

# ---------------------------------------------------------------- comme dans le navigateur, les six de front
with ThreadPoolExecutor(3) as ex:
    sondes = dict(zip(CHOISIS, ex.map(lambda k: O.sonde(k, [MODULES[k].riche], INFOS, liste=MODULES[k].liste), CHOISIS)))
for cle, s in sondes.items():
    hors = [f for f in s.get("note", ["?"]) if not f.startswith(("ndc_pdf/", "site/note_pdf/")) and f.split("/")[0] not in K.PAQUETS_ENTIERS]
    chk(f"{cle}, navigateur : la même note sans fontTools ni accélérateurs C, avec les seules polices et les seuls fichiers des deux paquets, sans charger numpy",
        "erreur" not in s and not s["fonttools"] and not s["rl_accel"] and [O.pages(o, brut=True) for o in s["sorties"]] == [MODULES[cle].pages]
        and set(s["polices"]) <= set(K.NOTE_POLICES) and s["numpy"] == s["numpy_ecran"] and not hors, s.get("erreur") or (hors, s.get("numpy"), s.get("numpy_ecran")))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
