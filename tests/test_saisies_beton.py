# -*- coding: utf-8 -*-
"""La saisie relue TELLE QUE SAISIE dans le béton — fondations de grues, SAF, taux d'armature, poutre et dalle (lot DH,
étape 4, P10 : K5.3c ; décision du bureau du 19/12/2026). Les cas FIGÉS de la correction, chacun avec l'écriture d'avant
dans son intitulé ; chacun rougit quand on retire sa correction (mutations jouées à la livraison, consignées dans le
rapport de la part).

1. Le moteur NOMME le côté d'une comparaison qui EST une saisie (``formules._verif(…, saisie=…)``, la grue) : l'écran et
   la note l'écrivent tels que saisis, et le côté CALCULÉ avec les décimales qui l'en départagent (``commun.ecart``) —
   jamais « pas 150,2 ≤ pas max 150 mm », jamais « 0,50 m < 0,50 m ».
2. Les efforts saisis des formules de la grue (P, Hh, Hs, M : ``formules.SAISIS``) s'écrivent tels que saisis.
3. Le SAF, le taux d'armature, la poutre et la dalle : dimensions, efforts, masse volumique, limite du sol.

    /usr/bin/python3.12 tests/test_saisies_beton.py
"""
import base64
import copy
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from api_web import commun as C  # noqa: E402
from api_web import fondation_grue as FG  # noqa: E402
from beton.fondation_grue import ecriture as W  # noqa: E402
from beton.fondation_grue import formules as FO  # noqa: E402
from outils_gardes import rejeu as RJ  # noqa: E402

OK, KO = [], []
ESPACES = re.compile(r"[\s\u00a0\u202f]+")


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:600]}]" if info and not cond else ""))


def clair(h: str) -> str:
    return ESPACES.sub(" ", RJ.texte_visible(h))


def textes(rep) -> str:
    return " | ".join(ESPACES.sub(" ", t) for _c, _s, t in RJ.lus(rep))


def depart(cle, nom):
    M = RJ.cas_reference()
    if nom == "neuve":
        return RJ.req(cle, {"action": "nouveau"})["etat"]
    etat, rep, _ = RJ.rejouer(cle, next(c for c in M.CAS[cle] if c["nom"] == nom)["pas"])
    return etat


def saisir(cle, etat, *saisies):
    for chemin, valeur in saisies:
        rep = RJ.req(cle, {"action": "modifier", "etat": copy.deepcopy(etat), "chemin": chemin.split("/"), "valeur": valeur})
        assert rep.get("ok") and not rep.get("message"), (chemin, valeur, rep.get("message") or rep.get("erreur"))
        etat = rep["etat"]
    return etat, RJ.req(cle, {"action": "calculer", "etat": copy.deepcopy(etat)})


def note(cle, etat) -> str:
    return " | ".join(ESPACES.sub(" ", t) for _p, t in RJ.note(cle, etat))


# ====================================================================== 1. le côté calculé d'une comparaison
def ecart():
    print("— 1. commun.ecart : le côté calculé départagé de la saisie")
    cas = [((150.4, 150.2, 0, 0), "150,4", "pas 150,2 contre le pas max 150,4 (avant : « pas 150,2 ≤ pas max 150 mm »)"),
           ((0.499, 0.5, 2, 2), "0,499", "distance 0,499 contre la distance mini 0,50 (avant : « 0,50 m < 0,50 m »)"),
           ((153.27, 150, 0, 0), "153", "une relation déjà dite garde la précision de sa ligne (« 153 », pas « 153,3 »)"),
           ((150.5, 150.5, 0, 0), "150,5", "deux valeurs ÉGALES s'écrivent égales (« 150,5 = 150,5 », pas « 151 »)"),
           ((0.62, 0.5, 2, 2), "0,62", "une distance au-dessus du minimum garde ses deux décimales"),
           # (lot DH, étape 5 : le bruit de l'arithmétique — un châssis tourné de 90° écrivait « 0,500000 m ≥ 0,50 m »)
           ((0.49999999999, 0.5, 2, 2), "0,50", "un écart que six décimales ne montrent pas : tenues pour égales, écrites égales"),
           ((150.50000000001, 150.5, 0, 0), "150,5", "la même règle quand l'égale demande une décimale de plus que la ligne")]
    for (x, ref, nd, ndr), att, nom in cas:
        vu = C.ecart(x, ref, nd, ndr)
        chk(f"ecart : {nom}", vu == att, vu)
    # le principe d'acier.formats.f_ecart : les décimales qui départagent sont celles du moteur (ici quand f_ecart les donne)
    from acier import formats as FMT
    chk("ecart : quand la ligne ne départage pas, ses décimales sont celles d'acier.formats.f_ecart (0,499 contre 0,5)",
        C.ecart(0.499, 0.5, 2, 2) == FMT.f_ecart(0.499, 0.5).replace("−", "-"), (C.ecart(0.499, 0.5, 2, 2), FMT.f_ecart(0.499, 0.5)))


def grue_comparaison():
    print("— 1. la grue : le moteur nomme la saisie d'une vérification ; l'écran et la note l'écrivent telle que saisie")
    v = {"cle": "support.etriers_centre", "nom": "Étriers", "piece": "4 brins Ø12 – 150,2 mm", "valeur": 150.2, "limite": 150.4,
         "unite": "mm", "taux": 150.2 / 150.4, "etat_classeur": "OK", "cellule_etat": "G168", "texte": None, "formules": [],
         "classeur": None, "saisie": "valeur"}
    t = clair(FG._comparaison(v, etat=False))
    chk("grue · « pas 150,2 ≤ pas max 150,4 mm » (avant : « pas 150 ≤ pas max 150 mm » ; K5.3c tel quel : « pas 150,2 ≤ "
        "pas max 150 mm »)", t == "pas 150,2 ≤ pas max 150,4 mm", t)
    p = dict(v, cle="pieux", nom="Sollicitation d'un pieu", valeur=63.8, limite=65.125, unite="T", saisie="limite",
             majoration={"facteur": 1.05, "valeur": 63.8 * 1.05})
    t = clair(FG._comparaison(p, etat=False))
    chk("grue · la capacité d'un pieu saisie 65,125 T : « capacité 65,125 T » (avant : « 65,1 T »)",
        t.endswith("≥ capacité 65,125 T") and "67,0" in t, t)
    h = dict(v, cle="support.hauteur", nom="Hauteur", valeur=550.0, limite=687.5, unite="mm", saisie="limite")
    t = clair(FG._comparaison(h, etat=False))
    chk("grue · la hauteur utile d, déduite exactement des saisies : « néc. 550 ≤ d 687,5 mm » (avant : « d 688 »)",
        t == "néc. 550 ≤ d 687,5 mm", t)
    # chaque vérification d'étriers, de hauteur et de pieu des trois schémas NOMME sa saisie
    from beton.fondation_grue import entree as E
    from beton.fondation_grue import moteur as MO
    manque = []
    for nom in ("BASE", "VAR4", "VAR8", "GWW"):
        r = MO.verifier(E.exemple(nom))
        for b in r["blocs"]:
            for vv in b["verifications"]:
                fin = vv["cle"].rsplit(".", 1)[-1]
                attendu = ("valeur" if fin.startswith("etriers") and vv["unite"] == "mm" else
                           "limite" if fin in ("hauteur", "pieux") else None)
                if vv.get("saisie") != attendu:
                    manque.append((nom, vv["cle"], vv.get("saisie"), attendu))
    chk("grue · chaque vérification des quatre classeurs nomme le côté saisi (étriers : la valeur ; hauteur et pieu : la "
        "limite ; les sections d'acier : aucun)", not manque, manque)


def grue_formules():
    print("— 2. la grue : les efforts saisis des formules (formules.SAISIS)")
    chk("SAISIS : P1, P2, et la charge P d'un pied, Hh, Hs, M (décision P10 D3 a)",
        set(FO.SAISIS) == {"P1", "P2", "P", "Hh", "Hs", "M"}, FO.SAISIS)
    from beton.fondation_grue import entree as E
    from beton.fondation_grue import moteur as MO
    lignes = []
    for nom, saisies in (("GWW", {"charges/H_hs": 141.125, "charges/M_s": 460.125}),
                         ("VAR4", {"charges/P": 474.125}), ("VAR8", {"charges/P": 474.125, "charges/H_hs": 133.125})):
        f = E.exemple(nom)
        for ch, x in saisies.items():
            E.poser(f, ch, x)
        r = MO.verifier(MO.normaliser(f))
        for b in r["blocs"]:
            for fx in b["sollicitations"]:
                lignes.append((nom, fx["nom"], " = ".join(W.morceaux(fx)[0][1:])))
    vus = [li for li in lignes if re.search(r"(?<![\d,])(?:141,13|460,13|474,13|133,13)(?!\d)", li[2])]
    chk("les substitutions écrivent P, Hh, Hs, M tels que saisis — « max(141,125/3, … », « 474,125 × 6 » (avant : "
        "« 141,13 », « 474,13 »)", not vus and any("141,125/3" in li[2] for li in lignes)
        and any("474,125" in li[2] for li in lignes), vus or lignes[:6])


# ====================================================================== 2 bis. la grue : une grandeur, un écrivain (K4.3)
def grue_ecrivains():
    """``nombres.metres`` est la COPIE NOMMÉE de ``commun.metres`` (valeur par valeur) ; la forme numérique de la grue est
    celle du kit quand aucun terme n'est nommé, et un terme nommé s'écrit comme son résultat ; un symbole et son indice
    ne se séparent jamais au repli d'une ligne (reliquat 21)."""
    from acier import substitution as SU
    from beton.fondation_grue import ecarts as X
    from beton.fondation_grue import moteur as MO
    from beton.fondation_grue import nombres as N
    from ndc_pdf import riche as RI
    vals = [0, 0.955, 6, 6.0004, 6.005, 6.125, 2.2222, -0.875, -1.5, 1234.5, 1234.567, 12.3456789, 0.0005, 1e-9, None,
            float("nan"), 2.675, 0.125, 1000.0, 99999.995]
    differents = [(v, N.metres(v), C.metres(v)) for v in vals if N.metres(v) != C.metres(v)]
    chk("nombres.metres (le moteur de la grue) est la copie nommée de commun.metres (l'écran) : mêmes textes sur "
        f"{len(vals)} valeurs (« 0,955 », « 6,00 », « 2,22 », « 1 234,50 », « −0,875 », « — »)", not differents, differents)
    toutes = []
    for ex in ("BASE", "GWW", "VAR4", "VAR8"):
        try:
            f = MO.exemple(ex)
        except Exception:  # noqa: BLE001
            continue
        res = MO.verifier(f)
        for b in res["blocs"]:
            for fx in b["sollicitations"] + [x for v in b["verifications"] for x in v["formules"]]:
                toutes.append(fx)
    kit, nommes = [], 0
    for fx in toutes:
        if not fx["gabarit"]:
            continue
        if fx.get("ecritures"):
            nommes += 1
            s_ = W.sub(fx)
            for ident, quoi in fx["ecritures"].items():
                attendu = {"exacte": N.exacte, "metres": N.metres}.get(quoi)
                v = s_.vals[ident][1]
                t = attendu(v) if attendu else N.resultat(v, N.ND_MOMENT if quoi == "moment" else N.ND_SECTION)
                if t not in W.numerique(fx):
                    kit.append((fx["nom"], ident, t, W.numerique(fx)))
        elif W.numerique(fx) != SU.numerique(W.sub(fx)):
            kit.append((fx["nom"], W.numerique(fx), SU.numerique(W.sub(fx))))
    chk(f"la forme numérique de la grue : sans terme nommé, CELLE DU KIT ({len(toutes) - nommes} formules) ; un terme nommé "
        f"(d, x, M max,éq, Ω inf — {nommes} formules) écrit comme son écrivain (« × 832,3 », « 0,25 × 3 777 »)",
        not kit and nommes > 0 and len(toutes) > 100, kit[:3])
    # (la photo de l'écran l'a trouvé : la hauteur utile au centre de gravité de DEUX LITS — une moyenne pondérée, une valeur
    #  CALCULÉE — s'écrivait par l'écrivain des valeurs exactes, « d = 632,069 mm » ; c'est un résultat, au dixième de mm)
    cas2 = next(c for c in RJ.cas_reference().CAS["fondation_grue"] if c["nom"].startswith("Greenwood, un second groupe"))
    t2 = textes(RJ.rejouer("fondation_grue", cas2["pas"])[1])
    dg, d1 = re.findall(r"centre de gravité des deux lits, d = (\S+) mm", t2), re.findall(r"dans un seul lit : d = (\S+) mm", t2)
    chk("grue · la hauteur utile au centre de gravité des deux lits, CALCULÉE, s'écrit au dixième (« d = 632,1 mm ») et celle "
        "d'un seul lit, exacte, telle quelle (« d = 638 mm ») — avant : « 632,069 », écrite comme une valeur exacte",
        bool(dg) and bool(d1) and all(len(x.partition(",")[2]) <= 1 for x in dg) and "632,1" in dg, (dg, d1))
    # reliquat 21 : chaque message d'écart des quatre classeurs, replié à toutes les largeurs de 60 à 400 pt
    coupes, n = [], 0
    for ex in ("BASE", "GWW", "VAR4", "VAR8"):
        try:
            f = MO.exemple(ex)
        except Exception:  # noqa: BLE001
            continue
        for e in MO.verifier(f)["ecarts"]:
            n += 1
            for w in range(60, 401, 7):
                lignes = [RI.texte_jetons(l) for l in RI.envelopper(e["message"], "Helvetica", 8, None, w)]
                for i in range(len(lignes) - 1):
                    if re.search(r"(?:^|\s)(?:R|RA|RB|M|V|Ω)$", lignes[i]) and re.match(r"(?:max|inf|éq|étriers)\b", lignes[i + 1]):
                        coupes.append((e["code"], w, lignes[i][-20:], lignes[i + 1][:20]))
    ordinaires = [s_ for s_ in X.SYMBOLES if " " in s_]
    chk(f"reliquat 21 : {n} messages d'écart repliés de 60 à 400 pt — aucune ligne ne finit par un symbole (R, RA, RB, M, V, Ω) "
        "dont l'indice (max, inf, éq, étriers) ouvre la suivante ; les symboles s'écrivent avec l'espace insécable",
        n > 0 and not coupes and not ordinaires, (coupes[:3], ordinaires))


# ====================================================================== 2 ter. les repères internes de l'écran (K2.6)
# (lot DH, étape 4, K2.6 — décision du bureau du 19/12/2026) Ce que l'œil lit à l'écran des charges sur plancher, des
# fondations de grue et de la poutre — chaque pas de leurs cas de référence — est lu par les motifs du JUGE COMMUN des notes
# (tests/outils_notes/juge_sans_taux.regle, IMPORTÉ, jamais recopié) : plus de « (P-3) », « l'application », « module
# Poutre », « cellule C222 », « l'écran Streamlit ». (La SAF : ses cas sont longs à rejouer, elle est lue par sa note et
# par la garde des notes au Traitement ; « le module » au sens de l'outil entre au juge au Traitement.)
MODULES_K26 = ("plancher", "fondation_grue", "poutre")
# les exclusions NOMMÉES, par nature : ce que le motif « cellule de classeur » du juge lit à l'écran de la grue et qui n'est
# PAS un repère dans la prose (décision du bureau du 19/12/2026, D4 ii : les COLONNES du classeur restent)
EXCLUSIONS_K26 = {"fondation_grue": (
    ("une colonne CELLULES du classeur (« classeur G145:G147 »), gardée", re.compile(r"^classeur G\d+(?::G\d+)?$")),
    ("le code d'un écart (E1 à E18) lu à la suite d'une case « … du classeur »", re.compile(r"^classeur E\d{1,2}$")),
    ("le nom d'une feuille du classeur (VAR4, VAR8)", re.compile(r"^classeur VAR\d$")))}


# « le module » AU SENS DE L'OUTIL (« le module reproduit… », « Écart module / SCIA ») : le juge commun ne le lit pas (son
# motif veut un nom à majuscule) ; il l'apprendra à la fusion (décision du bureau du 19/12/2026). Jusque-là, ce motif LOCAL
# de P10 le lit, avec ses exclusions NOMMÉES : la grandeur physique (le module d'Young, le module de réaction du sol, les
# modules déduits d'un essai) n'est pas un repère.
MODULE_OUTIL = re.compile(r"\b(?:le|du|au|ce|un|les|des|cette)\s+modules?\b|\bmodule\s*/\s*SCIA|SCIA\s*÷\s*module", re.I)
GRANDEUR_MODULE = re.compile(r"modules?\s+(?:d['’]\s?Young|de\s+Young|de\s+réaction|élastique|pressiométrique|E\b|"
                             r"déduits?|du\s+sol|œdométrique|oedométrique|de\s+déformation)", re.I)


# les exclusions NOMMÉES par leur phrase : un texte qu'un fichier hors de la part écrit à l'écran (api_web/note_cas.py, que
# P10 ne touche pas : la phrase de l'identification, commune aux notes à cas) — porté à la réunion, pas excusé en silence
EXCLUSIONS_PHRASE = (
    ("api_web/note_cas.py (hors de la part, intouchable) : « comme pour tous les modules : une seule source »",
     re.compile(r"comme pour tous les modules\s*:\s*une seule source")),)


def _lire_reperes(cle, nom, reps, vus):
    """Les repères internes que lisent, dans les réponses ``reps``, le juge commun (IMPORTÉ) et le motif local de l'outil."""
    from outils_notes import juge_sans_taux as JST
    n = 0
    for r in reps:
        if r is None or not r.get("ok"):
            continue
        n += 1
        for _ch, surf, t in RJ.lus(r):
            tt = JST.normaliser(t or "")
            for motif, rx in list(JST._REPERES) + [("« le module » au sens de l'outil (motif local)", MODULE_OUTIL)]:
                for m in rx.finditer(tt):
                    if any(ex.match(m.group(0)) for _q, ex in EXCLUSIONS_K26.get(cle, ())):
                        continue
                    if rx is MODULE_OUTIL and GRANDEUR_MODULE.match(tt[m.start() + len(m.group(0).split()[0]) + 1:]):
                        continue
                    if any(ex.search(tt[max(0, m.start() - 40):m.end() + 40]) for _q, ex in EXCLUSIONS_PHRASE):
                        continue
                    vus.append((cle, nom[:40], surf, motif, tt[max(0, m.start() - 50):m.end() + 30]))
    return n


def module_outil(textes):
    """Les « le module » au sens de l'outil que portent des textes (une note) : le motif local, ses exclusions nommées."""
    vus = []
    for t in textes:
        for m in MODULE_OUTIL.finditer(t):
            if GRANDEUR_MODULE.match(t[m.start() + len(m.group(0).split()[0]) + 1:]):
                continue
            if any(ex.search(t[max(0, m.start() - 40):m.end() + 40]) for _q, ex in EXCLUSIONS_PHRASE):
                continue
            vus.append(t[max(0, m.start() - 40):m.end() + 30])
    return vus[:4]


def reperes_ecran(cles=MODULES_K26, pas_en_plus=None, exemples=True):
    """[(module, cas, surface, motif, extrait)] : chaque repère interne lu à l'écran — chaque pas des cas de référence et,
    pour le plancher, ses notes d'EXEMPLE calculées (hourdis, dalle, prédalle : les engins, étançons et filières qui
    écrivent les lignes de l'effort tranchant) ; ``pas_en_plus`` : des requêtes jouées après chaque cas (une mutation)."""
    M_ = RJ.cas_reference()
    vus, n = [], 0
    for cle in cles:
        for c in M_.CAS.get(cle, []):
            _e, _rep, reps = RJ.rejouer(cle, c["pas"] + list(pas_en_plus or ()))
            n += _lire_reperes(cle, c["nom"], reps, vus)
        if cle == "plancher" and exemples:
            from api_web import plancher as PLA
            for ex in ("hourdis", "dalle", "predalle"):
                n += _lire_reperes(cle, f"exemple {ex}", [RJ.req(cle, {"action": "calculer", "etat": PLA.exemple(ex)})], vus)
    return vus, n


def ecran_k26():
    vus, n = reperes_ecran()
    # la SAF : un état (le 132 HC à appuis réels), calculé — ses cas de référence sont longs à rejouer
    from api_web import saf as SA
    n += _lire_reperes("saf", "132 HC", [RJ.req("saf", {"action": "calculer", "etat": SA._avec(
        dalle={"Lx": 9.0, "Ly": 9.0}, grue={"chassis": "liebherr-132hc-chassis-4600"})})], vus)
    chk(f"K2.6 · l'écran des charges sur plancher (cas de référence et exemples), des fondations de grue, de la poutre et de la "
        f"SAF ne porte aucun repère interne ({n} réponses lues par le juge commun des notes et le motif local « le module », "
        f"exclusions nommées : {sum(len(v) for v in EXCLUSIONS_K26.values()) + len(EXCLUSIONS_PHRASE)})", n > 0 and not vus,
        sorted(set(v[3:] for v in vus))[:6])
    # mutation : « (P-3) » remis dans la phrase de l'effort tranchant du plancher — le contrôle rougit
    from api_web import plancher as PLA
    vrai = PLA._texte_p3
    if vrai is not None:
        PLA._texte_p3 = lambda *a, **k: "(P-3) " + vrai(*a, **k)
        try:
            rouges, _ = reperes_ecran(("plancher",), exemples=False)
        finally:
            PLA._texte_p3 = vrai
        chk(f"mutation « (P-3) » remis dans la phrase de l'effort tranchant du plancher : le contrôle K2.6 rougit ({len(rouges)})",
            any(v[3] == "repère interne « P-n »" for v in rouges), rouges[:2])


# ====================================================================== 3. le SAF, le taux, la poutre, la dalle
def saf():
    print("— 3. le SAF : dimensions, distance mini, limite du sol")
    e0 = depart("saf", "dalle type, trois jeux de réactions (cahier des charges § 11)")
    etat, rep = saisir("saf", e0, ("dalle/h", "0,505"), ("grue/dmin", "0,505"), ("limite", "0,625"))
    t = textes(rep)
    chk("SAF · l'épaisseur 0,505 m et la distance mini 0,505 m écrites telles que saisies (avant : « 0,51 »)",
        "0,505" in t and not re.search(r"(?<![\d,])0,51(?!\d)", t), re.findall(r".{30}0,51(?!\d).{10}", t)[:4])
    chk("SAF · la limite du sol 0,625 kg/cm² telle que saisie (avant : « 0,63 kg/cm² »)",
        "0,625 kg/cm²" in t and "0,63 kg/cm²" not in t, re.findall(r".{20}0,6[23]\d? kg/cm².{5}", t)[:4])
    n = note("saf", etat)
    chk("SAF · la note : « 0,505 », « 0,625 » (avant : « 0,51 », « 0,63 »)",
        "0,505" in n and "0,625" in n and not re.search(r"(?<![\d,])0,(?:51|63)(?!\d)", n),
        re.findall(r".{30}0,(?:51|63)(?!\d).{10}", n)[:4])
    # (la photo de l'écran l'a trouvé : l'écriture « telle que saisie » des efforts dans les formules du module Dalles —
    #  K5.3c — écrivait aussi les efforts CALCULÉS d'une bande du SAF, « 71,604 × 10⁶ » sous « M⁺ = 71,6 kN·m » dans la
    #  même fenêtre. Les formules écrivent désormais l'effort comme l'en-tête : ``saf_armatures.effort``.)
    t0 = textes(RJ.req("saf", {"action": "calculer", "etat": copy.deepcopy(e0)}))
    tetes = re.findall(r"M⁺ = (\S+) kN·m · M⁻ = (\S+) kN·m · V à d = (\S+) kN", t0)
    vus_m = re.findall(r"= (?:√\()?(\S+) × 10⁶ / \(", t0)
    vus_v = re.findall(r"= (\S+) × 10³ / \(0,75", t0)
    chk("SAF · un effort CALCULÉ d'une bande s'écrit dans ses formules comme dans son en-tête (« M⁺ = 71,6 kN·m » : "
        "« 71,6 × 10⁶ » ; « V à d = 94,0 kN » : « 94,0 × 10³ ») — avant : « 71,604 », « 93,959 », écrits comme des saisies",
        bool(tetes and vus_m and vus_v) and set(vus_m) <= {x for p, m, _v in tetes for x in (p, m)}
        and set(vus_v) <= {v for _p, _m, v in tetes}, (tetes[:2], vus_m[:6], vus_v[:4]))
    # … et le V à d LU DANS SCIA, lui, EST une saisie (la valeur tapée va telle quelle au moteur) : tel que saisi partout
    # où la fenêtre le pose — l'en-tête de la bande, la ligne de l'effort tranchant, la formule de τ (avant : « 84,1 »)
    _e1, r1 = saisir("saf", e0, ("scia/bx_v", "84,125"), ("scia/by_v", "84,125"))
    t1 = textes(r1)
    lus_v = re.findall(r"V à d = (\S+) kN", t1)
    chk("SAF · V à d lu dans SCIA (une saisie) tel que saisi : « V à d = 84,125 kN (SCIA) », « 84,125 × 10³ » — avant : "
        "« 84,1 »", "V à d = 84,125 kN (SCIA)" in t1 and "= 84,125 × 10³" in t1 and set(lus_v) == {"84,125"},
        (sorted(set(lus_v)), re.findall(r"= (\S+) × 10³ / \(0,75", t1)[:4]))


def taux():
    print("— 3. le taux d'armature : la masse volumique, la longueur commerciale")
    e0 = depart("taux", "neuve")
    etat, rep = saisir("taux", e0, ("rho_acier", "7850,125"), ("rho_beton", "2500,125"), ("recouvrements/l_com", "12,005"))
    t = textes(rep)
    chk("taux · ρ_s = 7 850,125 kg/m³ et ρ_c = 2 500,125 kg/m³ tels que saisis (avant : « 7 850 », « 2 500 »)",
        "7 850,125 kg/m³" in t and "2 500,125 kg/m³" in t and not re.search(r"(?:7 850|2 500) kg/m³", t),
        re.findall(r".{20}(?:7 850|2 500)(?:,\d+)? kg/m³", t)[:4])
    chk("taux · dans la formule de la masse linéique, ρ_s tel que saisi : « × 7 850,125 » (avant : « 7850,1 », puis « 7850,125 »)",
        "× 7 850,125" in t and "7850,1" not in t and "7 850,1 " not in t, re.findall(r"π ×.{0,40}", t)[:2])


def poutre_dalle():
    print("— 3. la poutre et la dalle : l'écran et la note (lignes de saisie du générateur, ndc_pdf/data.py)")
    e0 = depart("poutre", "deux sections (sur appui M_sup = 90 kN·m)")
    etat, rep = saisir("poutre", e0, ("h", "60,5"), ("sections/0/M_inf", "120,125"), ("sections/0/V", "60,125"))
    t = textes(rep)
    chk("poutre · écran : M inf 120,125, V 60,125 et h 60,5 tels que saisis — bande, formules, lignes (avant : « 120,1 », "
        "« 60,12 »)", "120,125" in t and "60,125" in t and not re.search(r"(?<![\d,])(?:120,1|60,12|60,1)(?![\d])", t),
        re.findall(r".{30}(?<![\d,])(?:120,1|60,12|60,1)(?![\d]).{10}", t)[:4])
    n = note("poutre", etat)
    chk("poutre · note : « 120,125 », « 60,125 · 10³ », « h = 60,5 » ; jamais « 120,1 », « 60,1 », « 60 cm » (avant)",
        "120,125" in n and "60,125" in n and "60,5" in n
        and not re.search(r"(?<![\d,])(?:120,1|60,1)(?!\d)|(?<![\d,])60 cm", n),
        re.findall(r".{30}(?:(?<![\d,])(?:120,1|60,1)(?!\d)|(?<![\d,])60 cm).{10}", n)[:4])
    e0 = depart("dalle", "prédalle 22 cm : le treillis inférieur dans la peau (DAL5b)")
    etat, rep = saisir("dalle", e0, ("sections/0/Mx_inf", "15,125"), ("sections/0/V", "60,125"))
    t = textes(rep)
    chk("dalle · écran : M x,inf 15,125 et V 60,125 tels que saisis (avant : « 15,12 », « 60,12 »)",
        "15,125" in t and "60,125" in t and not re.search(r"(?<![\d,])(?:15,12|60,12|15,1|60,1)(?![\d])", t),
        re.findall(r".{30}(?<![\d,])(?:15,12|60,12|15,1|60,1)(?![\d]).{10}", t)[:4])
    n = note("dalle", etat)
    chk("dalle · note : « 15,125 », « 60,125 » (avant : « 15,1 », « 60,1 »)",
        "15,125" in n and "60,125" in n and not re.search(r"(?<![\d,])(?:15,1|60,1)(?!\d)", n),
        re.findall(r".{30}(?<![\d,])(?:15,1|60,1)(?!\d).{10}", n)[:4])


# ====================================================================== 4. les reliquats de P10 (étape 4)
_GROUPES_ORDINAIRES = re.compile(r"(?<![\d,])\d{1,3}(?: \d{3})+(?:,\d+)?(?![\d])")


def textes_poses(fabrique):
    """Les textes que le point d'écriture du kit POSE sur la page (le relevé des gardes des notes, ``ndc_pdf.releve_textes``),
    avec leurs vrais caractères — pdftotext rend l'espace fine par une espace : il ne peut pas juger les milliers."""
    from ndc_pdf import releve_textes as RT
    with RT.allume() as r:
        fabrique()
    return [t["texte"] for t in r.textes]


def milliers_notes():
    """Reliquat 16 : aucune espace ORDINAIRE entre deux groupes de chiffres dans les notes de la SAF, du plancher et de la
    grue (« 1 580,0 » à l'espace fine, plus à l'espace ordinaire) — mutation : note_saf._n rend l'espace ordinaire → rouge."""
    from api_web import note_saf as NS
    M_ = RJ.cas_reference()

    def note_de(cle):
        c = M_.CAS[cle][min(1, len(M_.CAS[cle]) - 1)]
        etat, _r, _ = RJ.rejouer(cle, c["pas"])
        return lambda: RJ.note(cle, copy.deepcopy(etat))
    fab = {cle: note_de(cle) for cle in ("saf", "plancher", "fondation_grue")}
    fautes, outil = {}, {}
    for cle, f in fab.items():
        tx = textes_poses(f)
        fautes[cle] = sorted({m.group(0) for t in tx for m in _GROUPES_ORDINAIRES.finditer(t)
                              if any(len(g) == 3 for g in m.group(0).split(" ")[1:])})[:5]
        outil[cle] = module_outil(tx)
    chk("reliquat 16 : les notes de la SAF, du plancher et de la grue n'écrivent aucun groupe de milliers à l'espace "
        "ordinaire (cas de référence)", not any(fautes.values()), fautes)
    from api_web import plancher as PLA
    chk("K2.6 · les notes de la SAF, du plancher et de la grue (cas de référence) ne disent plus « le module » au sens de "
        "l'outil (avant : « Écart module / SCIA », « la valeur du module », « le module publie »)", not any(outil.values()), outil)
    from outils_notes import juge_sans_taux as JST
    tx_ex = textes_poses(lambda: RJ.note("plancher", PLA.exemple("hourdis")))
    # (les lignes de l'effort tranchant — « sans partage par les joints », la part de l'annexe C — ne s'écrivent que dans
    #  la NOTE, et la garde des notes garde ses entrées d'avant jusqu'au Traitement : c'est ce contrôle-ci qui rougit)
    reperes_ex = [(motif, t[max(0, m.start() - 40):m.end() + 20]) for t in (JST.normaliser(x) for x in tx_ex)
                  for motif, rx in JST._REPERES for m in rx.finditer(t)]
    chk("K2.6 · la note d'exemple du plancher (hourdis : engin, étançon, filière — les lignes de l'effort tranchant) ne porte "
        "aucun repère interne lu par le juge commun (avant : « … sans partage par les joints (P-3) »)", not reperes_ex,
        reperes_ex[:4])
    coupables, n = dimensions_coupables(tx_ex + textes_poses(fab["plancher"]))
    chk(f"reliquat 15 · la note du plancher (l'exemple « hourdis » et le cas de référence) : {n} dimensions, chacune d'un "
        "tenant (avant : « semelle 150 × 150 mm », « 8 × 1,20 m » à l'espace ordinaire)", n >= 3 and not coupables, coupables[:4])
    vrai = NS._n
    NS._n = lambda x, nd=2: vrai(x, nd).replace(C.FINE, " ")
    try:
        rouge = [m.group(0) for t in textes_poses(fab["saf"]) for m in _GROUPES_ORDINAIRES.finditer(t)]
    finally:
        NS._n = vrai
    chk(f"mutation « _n rend l'espace ordinaire » (la note SAF d'avant) : le contrôle rougit ({rouge[:2]})", bool(rouge))


# une dimension « a × b [× c] unité » ; elle se lit COUPABLE quand une espace ORDINAIRE y entre (autour de « × » ou devant
# l'unité) : une fin de ligne peut alors la couper (reliquat 15 : « dalle 8,00 × ⏎ 8,00 × 0,50 m », « semelle 150 × ⏎ 150 »)
_DIMENSION = re.compile(r"\d[\d,]*(?:[ \u00a0\u202f]×[ \u00a0\u202f]\d[\d,]*)+[ \u00a0\u202f](?:mm|cm|m)\b")


def dimensions_coupables(tx):
    """Les dimensions des textes posés qui portent une espace ordinaire : (coupables, nombre de dimensions lues)."""
    vues = [m.group(0) for t in tx for m in _DIMENSION.finditer(t)]
    return [d for d in vues if " " in d], len(vues)


def sommets_saf():
    """K4.6 et reliquat 15, la NOTE de la SAF d'un 132 HC : les sommets des surfaces de charge à la française (« 2,264 ;
    1,854 ; … »), jamais le texte du fichier (« 2.264;1.854;… ») ; chaque dimension d'un tenant (les insécables autour de
    « × » et devant l'unité). Le registre des notes garde les entrées d'avant jusqu'au Traitement : c'est ce contrôle qui
    rougit si la correction est retirée."""
    from api_web import saf as SA
    etat = SA._avec(dalle={"Lx": 9.0, "Ly": 9.0}, grue={"chassis": "liebherr-132hc-chassis-4600"})
    tx = textes_poses(lambda: RJ.note("saf", copy.deepcopy(etat)))
    tout = " ".join(tx)
    machine = re.findall(r"\d\.\d{3};\d", tout)
    francais = re.findall(r"−?\d,\d{3} ; −?\d,\d{3}", tout)
    chk(f"K4.6 · la note SAF d'un 132 HC : les sommets des surfaces de charge à la française (« 2,264 ; 1,854 ; … », {len(francais)} "
        "paires), aucun texte du fichier (« 2.264;1.854;… »)", len(francais) >= 16 and not machine, (machine[:3], francais[:2]))
    chk("K2.6 · la note SAF d'un 132 HC ne dit plus « le module » au sens de l'outil (avant : « Écart module / SCIA », « les "
        "moments du module », « Remarques du module « Rigidité du sol » »)", not module_outil(tx), module_outil(tx))
    coupables, n = dimensions_coupables(tx)
    chk(f"reliquat 15 · la note SAF d'un 132 HC : {n} dimensions, chacune d'un tenant (avant : « 0,58 × 0,40 m », « 4,60 × 4,60 m » "
        "à l'espace ordinaire)", n >= 5 and not coupables, coupables[:4])


def signe_saf():
    """Reliquat 38 : les écrivains du MOTEUR de la SAF écrivent le signe « − » (``acier.ecriture.signe``, l'écrivain du signe
    du moteur) — avant « -1,25 », « -5,0 % »."""
    from saf.fondation_grue import armatures as AR
    from saf.fondation_grue import chassis as CHS
    from saf.fondation_grue import positions as PO
    from saf.fondation_grue import projet as PJ
    from saf.fondation_grue import scia as SCI
    vus = {"armatures._fr2": AR._fr2(-1.25), "armatures._fr_cm": AR._fr_cm(-12.5), "armatures._fr_m": AR._fr_m(-1.25),
           "chassis._nombre": CHS._nombre(-1.25), "chassis._m": CHS._m(-1.25), "positions._nombre": PO._nombre(-1.25),
           "projet._fr": PJ._fr(-1.25), "scia._pct": SCI._pct(-5.0)}
    fautes = {k: v for k, v in vus.items() if "-" in v or "−" not in v}
    chk("reliquat 38 · les écrivains du moteur de la SAF écrivent le signe « − » : " + " ; ".join(f"{k} {v}" for k, v in vus.items())
        + f" ; « +30,0 » garde son plus ({SCI._pct(30.0)})", not fautes and SCI._pct(30.0) == "+30,0", fautes)
    # la COPIE NOMMÉE (le moteur de la SAF ne charge pas acier/) : saf.fondation_grue.signe = acier.ecriture.signe
    from acier import ecriture as AEC
    from saf.fondation_grue import signe as SSG
    textes = ("-1,25", "-0,00", "-0", "0,00", "12,5", "—", "−3", "-1 234,5", "-0,001", "+30,0", "-", "", "-0,0 %", "abc")
    ecarts = [(t, SSG.signe(t), AEC.signe(t)) for t in textes if SSG.signe(t) != AEC.signe(t)]
    chk(f"reliquat 38 · saf/fondation_grue/signe.py est la copie NOMMÉE de acier.ecriture.signe ({len(textes)} textes)",
        not ecarts, ecarts)


def refus_k45():
    """K4.5 : un refus répète la saisie par l'écrivain de la saisie et du signe, un texte entre « », une valeur non finie."""
    from beton import refus as RF
    # beton/refus.nombre et repete sont les COPIES NOMMÉES de acier.ecriture.exacte et repete (les moteurs béton ne chargent
    # pas acier/) ; lot DH, étape 5 : douze chiffres significatifs — à six décimales, 355,0000001 refusé se répétait « 355 »
    import random
    from acier import ecriture as AEC
    hasard = random.Random(19122026)
    vals = [0, 1, -1, 0.5, -0.5, 2.5, -20, 5000.5, 1234567.125, 4e-7, 5e-7, -4e-7, 1e15, 12.3456785, 2.0049999, 99.9999995,
            1 / 3, -1 / 3, 1e30, 7850.125, -0.875, 100000, None, float("nan"), float("inf"), 355.0000001, 1e-9, 10 ** 30,
            999999999999.95, 123456789012.5, 99.99999999999]
    vals += [hasard.uniform(-1e6, 1e6) for _ in range(500)] + [round(hasard.uniform(-1e4, 1e4), hasard.randint(0, 7))
                                                               for _ in range(500)]
    ecarts = [(x, RF.nombre(x), AEC.exacte(x)) for x in vals if RF.nombre(x) != AEC.exacte(x)]
    chk(f"K4.5 · beton/refus.nombre est la copie NOMMÉE de acier.ecriture.exacte ({len(vals)} valeurs)", not ecarts, ecarts[:4])
    autres = vals + ["abc", "", "x" * 80, True, False, [1, 2], (), {"a": 1}, object()]
    ecarts = [(str(x)[:40], RF.repete(x), AEC.repete(x)) for x in autres if RF.repete(x) != AEC.repete(x)]
    chk(f"K4.5 · beton/refus.repete est la copie NOMMÉE de acier.ecriture.repete ({len(autres)} valeurs, de toute sorte)", not ecarts,
        ecarts[:4])
    chk("K4.5 · une valeur refusée ne se répète jamais arrondie à une valeur admise : 355,0000001, pas « 355 »",
        RF.repete(355.0000001) == AEC.repete(355.0000001) == "355,0000001", (RF.repete(355.0000001), AEC.repete(355.0000001)))
    from beton.poutre import entree as PE
    from beton.taux import entree as TE
    from beton.fondation_grue import conception as CO
    vus = []
    for f, args in ((PE._nombre, (-20.0, "Enrobage", 0.0)), (PE._entier, (2.5, "Taux/arrondi"))):
        try:
            f(*args)
        except ValueError as e:
            vus.append(str(e))
    try:
        CO._nombre("retour des barres", 5000.5, 0, 5000)
    except ValueError as e:
        vus.append(str(e))
    try:
        CO._nombre("retour des barres", float("nan"), 0, 5000)
    except ValueError as e:
        vus.append(str(e))
    ok = (RF.repete(-20.0) == "\u221220" and RF.repete(2.5) == "2,5" and RF.repete("abc") == "« abc »"
          and RF.repete(float("nan")) == "une valeur non finie" and RF.repete(5000.5) == "5\u202f000,5"
          and any("(reçu \u221220)" in v for v in vus) and any("(reçu 2,5)" in v for v in vus)
          and any("5\u202f000,5 hors du domaine (0 à 5\u202f000)" in v for v in vus)
          and any("une valeur non finie" in v for v in vus) and not any(re.search(r"reçu -|\d\.\d|nan\b|'", v) for v in vus)
          and TE.nombre_fr(-20.0) == "\u221220")
    chk("K4.5 · un refus répète la saisie par l'écrivain de la saisie et du signe : « (reçu −20) », « (reçu 2,5) », « 5 000,5 hors "
        "du domaine (0 à 5 000) », « une valeur non finie » ; un texte entre « » (avant : « reçu -20.0 », « 5000.5 », « nan »)",
        ok, vus)


def _lignes_rappel(svg: str, rappel: str):
    """Les lignes DESSINÉES d'un rappel, dans l'ordre : les ``<text>`` consécutifs qui le recomposent, [(x, taille, texte)]."""
    import html as H
    txts = [(float(x), float(fs), H.unescape(t))
            for x, fs, t in re.findall(r'<text x="([-\d.]+)"[^>]*?font-size="([\d.]+)"[^>]*>([^<]*)</text>', svg)]
    for i in range(len(txts)):
        acc = []
        for j in range(i, len(txts)):
            acc.append(txts[j])
            joint = " ".join(t for _x, _fs, t in acc)
            if joint == rappel:
                return acc
            if not rappel.startswith(joint + " "):
                break
    return []


def _lue_coupee(lignes):
    """Une ligne du rappel qui se lit COUPÉE : un nombre en fin de ligne (son unité sur la suivante), « mm » ou « · » en tête."""
    return [t for _x, _fs, t in lignes if re.search(r"\d$", t) or re.match(r"(·|mm\b)", t)]


def largeur_ecran_tenue():
    """``C.largeur_ecran`` est la copie NOMMÉE de ``dessin_profil.largeur_ecran`` : celle-ci est lue dans le SOURCE (ast),
    sans charger dessin_profil (numpy et le moteur des barres), et les deux sont comparées caractère par caractère."""
    import ast
    with open(os.path.join(RACINE, "api_web", "dessin_profil.py"), encoding="utf-8") as f:
        arbre = ast.parse(f.read())
    noms = {"LARGEUR_ECRAN", "_NULS", "_ETROITS", "_LARGES", "_sorte", "largeur_ecran"}
    corps = [n for n in arbre.body if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in noms for t in n.targets))
             or (isinstance(n, ast.FunctionDef) and n.name in noms)]
    ns = {}
    exec(compile(ast.Module(body=corps, type_ignores=[]), "dessin_profil (extrait)", "exec"), ns)  # noqa: S102
    caracteres = [chr(c) for c in range(32, 0x2200)] + list("\u200b\u200c\u200d\u2060")
    ecarts = [(ch, gras) for ch in caracteres for gras in (False, True)
              if C.largeur_ecran(ch, 10.0, gras) != ns["largeur_ecran"](ch, 10.0, gras)]
    return len(corps) == 6 and C.LARGEUR_ECRAN == ns["LARGEUR_ECRAN"] and not ecarts, (len(corps), ecarts[:6])


def repli_rappel():
    """K1.6 : le rappel du jeu de pose sous un dessin d'armatures se REPLIE à la largeur de son dessin — la poutre
    (api_web/coupe_ba.py), la dalle et la prédalle (dessin_dalle.rappel_replie). Mesuré par l'estimation de l'écran
    (``C.largeur_ecran``) : aucune ligne plus large que le dessin, rien de perdu, aucun nombre séparé de son unité. Avant :
    une seule ligne, 118 unités au-delà du bord droit de la vue d'une dalle de 20 cm ; la poutre de 8 cm, 500 pour 260."""
    from api_web import coupe_ba as CB
    ok_tie, info = largeur_ecran_tenue()
    chk("K1.6 · C.largeur_ecran (copie nommée) = dessin_profil.largeur_ecran : la table et chaque caractère, maigre et gras",
        ok_tie, info)
    # la poutre : chaque coupe dessinée est relevée (coupe_ba.coupe enveloppée), avec sa largeur [x0, x1]
    vus, orig = [], CB.coupe

    def releve(geo, *a, **k):
        r = orig(geo, *a, **k)
        vus.append((geo, r))
        return r

    fautes, replies, n = [], 0, 0
    CB.coupe = releve
    try:
        for b in ("8", "15", "20", "30", "60"):
            vus.clear()
            saisir("poutre", depart("poutre", "neuve"), ("b", b))
            for geo, r in vus:
                rappel = C.rappel_jeu(geo.get("jeu_pose"), geo.get("arrondi"), "Lits dessinés")
                lignes, large = _lignes_rappel(r["svg"], rappel), r["x1"] - r["x0"]
                n += 1
                replies += len(lignes) > 1
                # (lot DH, étape 5, la suite SUIT : les textes d'une composition sont agrandis, une coordonnée s'écrit au centième)
                trop = [(t, round(C.largeur_ecran(t, fs), 1), round(large, 1)) for x, fs, t in lignes
                        if C.largeur_ecran(t, fs) > large + 0.01 or x < r["x0"] - 0.01]
                if not lignes or trop or _lue_coupee(lignes):
                    fautes.append((f"poutre b = {b} cm", trop or _lue_coupee(lignes) or "rappel introuvable"))
    finally:
        CB.coupe = orig
    # la dalle et la prédalle : le rappel est posé à x = 0, la vue finit à son viewBox
    for typ in ("coulee", "predalle"):
        for b in ("20", "30", "100"):
            etat, rep = saisir("dalle", depart("dalle", "neuve"), ("type", typ), ("b", b))
            dl = etat["dalles"][0]
            rappel = C.rappel_jeu(dl.get("jeu_premier_lit"), dl.get("arrondi"), "Barres dessinées")
            trouve = 0
            for v in rep.get("vues") or []:
                svg = v.get("svg") or ""
                lignes = _lignes_rappel(svg, rappel)
                if not lignes:
                    continue
                trouve += 1
                vx, _vy, vw, _vh = (float(t) for t in re.search(r'viewBox="([^"]+)"', svg).group(1).split())
                replies += len(lignes) > 1
                trop = [(t, round(x + C.largeur_ecran(t, fs), 1), round(vx + vw, 1)) for x, fs, t in lignes
                        if x + C.largeur_ecran(t, fs) > vx + vw + 1e-6]
                if trop or _lue_coupee(lignes):
                    fautes.append((f"{typ} b = {b} cm", trop or _lue_coupee(lignes)))
            n += trouve
            if not trouve:
                fautes.append((f"{typ} b = {b} cm", "rappel introuvable"))
    chk(f"K1.6 · le rappel du jeu de pose tient dans son dessin : poutre (b de 8 à 60 cm), dalle et prédalle (bandes de 20 à "
        f"100 cm) — {n} dessins, {replies} repliés ; aucune ligne plus large, rien de perdu, aucun « 5 ⏎ mm » ni « ⏎ · » (avant : "
        "une ligne, hors de la vue)", n >= 11 and replies >= 6 and not fautes, fautes)


def main():
    ecart()
    grue_comparaison()
    grue_formules()
    grue_ecrivains()
    if "--sans-ecran" not in sys.argv:
        ecran_k26()
    saf()
    taux()
    poutre_dalle()
    signe_saf()
    refus_k45()
    repli_rappel()
    milliers_notes()
    sommets_saf()
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:200])
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
