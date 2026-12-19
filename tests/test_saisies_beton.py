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
           ((0.62, 0.5, 2, 2), "0,62", "une distance au-dessus du minimum garde ses deux décimales")]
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


def taux():
    print("— 3. le taux d'armature : la masse volumique, la longueur commerciale")
    e0 = depart("taux", "neuve")
    etat, rep = saisir("taux", e0, ("rho_acier", "7850,125"), ("rho_beton", "2500,125"), ("recouvrements/l_com", "12,005"))
    t = textes(rep)
    chk("taux · ρ_s = 7 850,125 kg/m³ et ρ_c = 2 500,125 kg/m³ tels que saisis (avant : « 7 850 », « 2 500 »)",
        "7 850,125 kg/m³" in t and "2 500,125 kg/m³" in t and not re.search(r"(?:7 850|2 500) kg/m³", t),
        re.findall(r".{20}(?:7 850|2 500)(?:,\d+)? kg/m³", t)[:4])
    chk("taux · dans la formule de la masse linéique, ρ_s tel que saisi : « × 7850,125 » (avant : « 7850,1 »)",
        "× 7850,125" in t and "7850,1 " not in t, re.findall(r"π ×.{0,40}", t)[:2])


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


def main():
    ecart()
    grue_comparaison()
    grue_formules()
    saf()
    taux()
    poutre_dalle()
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:200])
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
