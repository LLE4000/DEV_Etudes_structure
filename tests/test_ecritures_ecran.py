# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « une grandeur, une écriture par écran » (lot DH, étape 5, S3 points 6 et 7 bis — décisions du bureau du
23/12/2026 ; reliquat 61 c), et ses quatre voisines.

Elle rejoue CHAQUE pas de CHAQUE cas de référence des vingt modules, chaque rubrique des bibliothèques et vingt et un de leurs états
(``ETATS_BIB`` : des saisies au-delà de mille, à virgule ou négatives, chaque élément au feu) — une réponse = un écran : les données,
les résultats, les vues, les dessins, les fenêtres —, et rougit quand
1. la même GRANDEUR — même symbole, même unité, même valeur — s'y lit de DEUX façons : « V_Ed 125 » et « 125,0 », « L = 7,2 m » et
   « 7,20 m », « N/mm² » et « MPa », « kNm » et « kN·m ». Une saisie s'écrit partout avec les décimales de SON champ, plus celles
   qu'on a tapées (``commun.num(…, nd=)``, ``commun.saisie(x, nd)``) ;
2. un SYMBOLE s'y lit sans son indice (« VEd », « fub/γM2 » à côté de V_Ed) ou avec le TIRET BAS de la notation interne (« d = h −
   y_G ») : les règles de l'écran, ``commun.indices`` et ``commun.symb_math``, ne doivent plus rien avoir à changer dans ce que l'œil
   lit ; et, sans passer par la liste de l'écran, le même symbole ne s'y lit pas avec ET sans son indice (« Mmax » à côté de M_max :
   ``regle_grandeur.deux_notations``) ;
3. un RÉSULTAT porte les décimales d'une saisie (trois au moins, et cinq chiffres significatifs au moins : « 12,192 j »,
   « 18,964 kg/m »). Un TERME d'une formule écrite avec ses valeurs garde les siens (il faut refaire le calcul à la main), et un
   résultat REPRIS dans la formule suivante aussi (décision D4 a : la même valeur sur sa ligne et dans la suivante) ;
4. un nombre d'au moins quatre chiffres s'y lit SANS son espace des milliers (« 0,04 × 1000 × 200 = 8 000 mm² ») : la règle de
   l'écran, ``commun.milliers``, ne doit plus rien avoir à grouper, et la lecture propre de la garde (``regle_grandeur.colles``, qui
   n'appelle pas cette règle) ne voit aucun nombre collé dans une formule — dessins compris ;
5. les arguments d'un min() ou d'un max() s'y séparent par une VIRGULE (« max(… − 1 004, 515,29 − … ») : la virgule est décimale, le
   séparateur est « ; », comme dans les notes (``commun.arguments`` ; ``regle_grandeur.virgules`` lit sans elle).

La lecture et les règles : tests/outils_gardes/regle_grandeur.py. Les exceptions sont NOMMÉES par nature (``EXCEPTIONS``), chacune
sert ; ce qu'une autre part de l'étape corrige en même temps est nommé dans ``EN_ATTENTE`` — la fusion la VIDE.

    /usr/bin/python3.12 tests/test_ecritures_ecran.py            (quelques minutes : voir « Durée »)
    /usr/bin/python3.12 tests/test_ecritures_ecran.py bois sol   (une passe RESTREINTE à des modules ; « bibliotheques »)"""
import collections
import importlib
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RACINE, os.path.join(RACINE, "tests")]

from outils_gardes import regle_grandeur as RG  # noqa: E402
from outils_gardes import rejeu as RJ  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import routeur as RO  # noqa: E402

OK, KO = [], []
T0 = time.time()


def chk(nom, cond, info=""):
    (OK if cond else KO).append(nom)
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + "\n        | ".join(str(x)[:420] for x in (info if isinstance(info, list) else [info]))),
          flush=True)


# ====================================================================== les exceptions NOMMÉES
# (nom, règle — 1 grandeur, 2 symbole, 3 résultat, 4 milliers —, modules (vide : tous), motif cherché dans « chemin | symbole | contexte », raison)
EXCEPTIONS = [
    ("le repère d'un objet", 1, (), re.compile(r"\| [A-Z]\d+ \|"),
     "« H5 », « P1 », « M2 » nomment un hourdis, une poutre, un montant : la case voisine n'est pas leur valeur"),
    ("un dessin de l'écran", 2, (), re.compile(r"^/vues/\d+/svg \|"),
     "les symboles d'un DESSIN ont leur juge (le bloc « dessins » du harnais) ; cette règle lit les panneaux, les tableaux, les fenêtres"),
    ("le bandeau d'un refus", 2, (), re.compile(r"^/message \| [^|]*_"),
     "un refus s'écrit dans UNE notation (« t_w », « N_Ed ») et le bandeau de la page pose l'indice (js/commun.js, ``toast``)"),
    ("le code d'un article de la base", 2, ("prix_grues",), re.compile(r"\| [A-Z]{2,}(?:_[A-Z]+)+ \|"),
     "« CAM_LOC », « TW_PED_CH » : le code d'un article de la base des prix, tel qu'elle le nomme — pas un symbole"),
    ("la bulle et la carte d'un point de cordon", 1, ("soudures",),
     re.compile(r"\| (?:τ∥|τ⊥|σ⊥|q) \| \S+ = (?P<x>−?[\d\u202f]+,\d)(?: \S+)? / \S+ = (?P=x)0(?: |$)"),
     "la bulle au survol écrit ses contraintes à UNE décimale, la carte à deux (la spécification de l'écran, api_web/soudures_carte.py) : quand "
     "la seconde est nulle, la même valeur s'y lit de deux façons (« 30,0 », « 30,00 »)"),
    ("le tassement, au dixième puis au centième", 1, ("sol",), re.compile(r"\| w \|"),
     "« w = 8,4 mm » dans le résultat et le tableau ; la ligne de calcul, que k = q_net / w reprend, l'écrit au centième (« 8,40 mm ») : deux "
     "arrondis d'une même valeur, égaux quand le second chiffre est nul"),
    ("l'espacement des latérales et celui des étriers", 1, ("poutre",), re.compile(r"\| smax \|"),
     "« Peau s_max 30 cm » est une saisie (les latérales automatiques), « s_max = min(0,75·d ; 30 cm) = 30,0 cm » la limite des étriers, tronquée "
     "au mm : deux grandeurs"),
    ("un coefficient ou une cote publiés", 3, ("bib:acier", "bib:autres", "bib:beton"), re.compile(r"ISO 724|^/tableau \||^/pourquoi \|"),
     "les tableaux de coefficients des plaques, les diamètres de filetage de l'ISO 724, le tableau historique de h_u : les chiffres publiés"),
    ("une charge linéique du bois", 3, ("bois",), re.compile(r"p_d = |= [\d,]+ kN/m \|"),
     "g et p_d au millième de kN/m, dans le dessin comme dans la fenêtre (décision 7 bis : « p_d du bois ») ; la formule suivante les reprend"),
    ("une colonne qui aligne ses décimales", 3, ("sol", "taux"), re.compile(r"\| [\d,\u202f ]+ \| [\d,\u202f ]+ \|"),
     "les tassements d'une tranche (mm, au millième), les longueurs du bordereau : une colonne garde les décimales de sa plus petite valeur"),
    ("le nom d'une fiche", 4, ("plancher",), re.compile(r"(?:OSB/3|composite) · (?:1000 × )?1[02][05]0"),
     "« Panneau OSB/3 · 1250 × 625 × 18 », « Plaque de grue composite · 1000 × 1000 » : le nom de la fiche, la clé qu'une note enregistrée retient"),
    ("la taille d'un profilé", 4, ("bib:autres",), re.compile(r"^/tableau \|.*\| 900 \| 1000 \|"),
     "les puces HEA, HEB, HEM… de l'éditeur de sections : « 1000 » finit la désignation « HEA 1000 »"),
]
# ce qu'une AUTRE part de l'étape 5 corrige en même temps : {(règle, module, symbole, nombre ou endroit) : la part et le fichier}. La fusion
# la VIDE ; une entrée qui ne sert plus se dit (elle est à ôter), elle ne rougit pas
EN_ATTENTE = {
    # les dessins des notes, qui servent aussi à l'écran (part E2) : R et H à deux décimales au moins (« R = 35 kN » à côté de « 35,00 »)
    (1, "corniere", "R"): "E2 — acier/corniere/schemas.py : R à deux décimales au moins (EC.saisie(R, 2))",
    (1, "corniere", "H"): "E2 — acier/corniere/schemas.py : H, calculé, à deux décimales",
    (1, "assemblages", "C"): "E2 — acier/assemblages/pied_poteau/platine_beton/schemas.py : la résultante C, calculée, à une décimale comme la fenêtre",
    # les dessins de l'écran (part E2b)
    (1, "flambement", "NEd"): "E2b — api_web/dessin_flambement.py : N_Ed telle que tapée (C.saisie(N))",
    (1, "soudures", "Mx"): "E2b — le croquis du cas C5 : l'effort tel que tapé",
    (1, "soudures", "V"): "E2b — acier/soudures/schemas.py : l'effort d'un gabarit tel que tapé (« V = 60 kN », pas « 60,0 »)",
    (1, "soudures", "N"): "E2b — la même légende, C1 en ELS",
    # les écritures des notes (part E3b)
    (1, "plancher", "γG"): "E3b — plancher/charges/methode.py : γ_G avec son indice",
    (1, "plancher", "γQ"): "E3b — plancher/charges/methode.py : γ_Q avec son indice",
    **{(2, "plancher", s): "E3b, E2b — plancher/charges/methode.py et la vue « Méthode » : chaque symbole avec son indice"
       for s in ("γQ", "fy", "γM0", "αb", "τadm,I", "u1", "fcd")},
    # les milliers des dessins (parts E2, E2b) et ceux que l'écrivain du kit et des soudures pose (part E3b : ``acier.ecriture.milliers``)
    (4, "garde_corps", "/vues"): "E2, E3b — les cotes du dessin par ``AF.saisie``, qui groupe chez E3b (« H = 1 100 »)",
    (4, "assemblages", "/vues"): "E2 — platine_beton/schemas.py : « C = 2 000,0 kN », la bande « N_Ed = 1 770 »",
    (4, "soudures", "/vues"): "E3b — acier/soudures/affichage.py : la carte des contraintes « 1 236 N/mm »",
    (4, "plancher", "/vues"): "E2b — api_web/dessin_plancher.py : « M_Rd 44 à 1 006 kN·m » par C.saisie",
    (4, "bib:beton", "/tableau"): "E2b — api_web/dessin_biblio_hourdis.py : la cote 1 196 de la coupe",
    (3, "garde_corps", "10,296"): "E3b — le kit des formules : une valeur reprise a la même écriture sur les deux lignes (« 10,296 », puis « 10,3/2 »)",
}


# (24/12/2026) LES BIBLIOTHÈQUES HORS DE LEUR ÉTAT PAR DÉFAUT : la garde n'y lisait que la page d'arrivée de chaque rubrique — un poteau au feu
# écrivait « N_Ed,fi / N_Rd » sans indices, un effort de 1 250 kN « 1250 / 60,29 », la largeur « 1250 mm » à côté de « 1 250 mm ». Des
# saisies au-delà de mille, à virgule, négatives, et chaque élément au feu : (bibliothèque, rubrique, paramètres de l'adresse)
ETATS_BIB = [
    ("beton", "sections", {"mode": "barres", "As_req": "2800"}),
    ("beton", "sections", {"mode": "nappe", "As_req": "1250,5"}),
    ("beton", "enrobages", {"element": "poutre", "b": "1250", "feu": "R120"}),
    ("beton", "enrobages", {"element": "voile", "e": "1250", "feu": "R120"}),
    ("beton", "enrobages", {"element": "dalle", "h": "1250", "feu": "R120"}),
    ("beton", "enrobages", {"element": "poteau", "b": "1250", "h_grand": "1500", "feu": "R120", "methode": "formule", "l0_fi": "3"}),
    ("beton", "enrobages", {"element": "poteau", "b": "350", "feu": "R90", "methode": "formule", "l0_fi": "3", "mu_fi": "0,55"}),
    ("beton", "enrobages", {"element": "poteau", "b": "1250", "feu": "R120", "methode": "tableau", "mu_fi": "0,4"}),
    ("beton", "enrobages", {"element": "poutre", "b": "-20,5", "phi": "-3"}),
    ("beton", "ancrages", {"c_d": "-20,5", "taux": "-1", "p": "1250"}),
    ("beton", "hourdis", {"M_Ed": "1250", "V_Ed": "1100,5"}),
    ("beton", "hourdis", {"M_Ed": "125", "V_Ed": "-20,5", "vue": "gamme"}),
    ("acier", "profils", {"f1": "Iy", "min1": "1000", "max1": "20000,5", "f2": "Wel_y", "min2": "1250"}),
    ("acier", "boulons", {"boulon": "M36", "classe": "10.9", "Fv": "1250", "Ft": "1100,5"}),
    ("acier", "boulons", {"mode": "precontraints", "mu": "0,3", "Fvg": "1250", "Ftg": "1100", "Fv": "1250", "Ft": "20"}),
    ("acier", "barres", {"Fv": "1250", "Ft": "1100,5"}),
    ("autres", "poutres", {"vue": "calculer", "modele": "appuis", "L1": "12,5", "n": 2, "t1": "q", "v1": "1250", "t2": "P", "v2": "-1100,5",
                           "rig": "libre", "E": "35000", "I": "83560", "x": "3"}),
    ("autres", "poutres", {"vue": "calculer", "modele": "appuis", "L1": "6,005", "t1": "C", "v1": "-1250", "a1": "2", "rig": "bois", "sec": "libre",
                           "bw": "1200,5", "hw": "1250", "g": "f"}),
    ("autres", "poutres", {"vue": "calculer", "modele": "continue", "nt": 2, "L1": "8", "L2": "2", "t1": "q", "v1": "1250", "g": "f"}),
    ("autres", "poutres", {"vue": "calculer", "modele": "console", "L1": "250", "v1": "-7e6", "n": 1}),
    ("autres", "plaques", {"vue": "calculer", "a": "12,5", "b": "8", "t": "1250", "q": "-1100", "mat": "autre", "E": "35000", "nu": "0,2"}),
]


def excuse(regle: int, module: str, texte: str, servies: set):
    for nom, r, modules, motif, _raison in EXCEPTIONS:
        if r == regle and (not modules or module in modules) and motif.search(texte):
            servies.add(nom)
            return nom
    return None


def juger(module: str, rep: dict, connues: set, servies: set, attendues: set) -> list:
    """[(règle, clé, texte)] des fautes d'un écran, exceptions ôtées."""
    out = []
    for (sym, uni, val), e in RG.doubles(rep).items():
        ecrits = " / ".join(sorted(f"{a} = {b} {u}".strip() for a, b, u in e))
        txt = f"{' '.join(x[0] for x in e.values())} | {sym} | {ecrits}"
        if (1, module, sym) in EN_ATTENTE:
            attendues.add((1, module, sym))
        elif not excuse(1, module, f"{txt} |", servies):
            out.append((1, (sym, ecrits), f"{ecrits}   ← " + "  ;  ".join(x[0][:110] for x in e.values())))
    for mot, sym, ch, ctx in RG.deux_notations(rep):
        if (2, module, mot) in EN_ATTENTE:
            attendues.add((2, module, mot))
        elif not excuse(2, module, f"{ch} | {mot} | {ctx}", servies):
            out.append((2, (mot, sym), f"{mot} à côté de {sym} — {ch} : …{ctx}…"))
    for ch, h in RG.fragments(rep):
        for sym, ctx in RG.bruts(h) + RG.tirets(h):
            if (2, module, sym) in EN_ATTENTE:
                attendues.add((2, module, sym))
            elif not excuse(2, module, f"{ch} | {sym} | {ctx}", servies):
                out.append((2, (sym,), f"{sym} — {ch} : …{ctx}…"))
        for nb, ctx in RG.trop_precises(h, connues):
            if (3, module, nb) in EN_ATTENTE:
                attendues.add((3, module, nb))
            elif not excuse(3, module, f"{ch} | {ctx}", servies):
                out.append((3, (re.sub(r"\d", "#", ctx[-52:]),), f"{nb} — {ch} : …{ctx}…"))
        for nb, ctx in RG.sans_milliers(h):
            endroit = "/" + ch.split("/")[1]
            if excuse(4, module, f"{ch} | {ctx}", servies):
                continue
            if (4, module, endroit) in EN_ATTENTE:
                attendues.add((4, module, endroit))
            else:
                out.append((4, (endroit, re.sub(r"\d", "#", ctx[-40:])), f"{nb} — {ch} : …{ctx}…"))
        for ctx in RG.virgules(h):
            out.append((5, (re.sub(r"\d", "#", ctx),), f"{ch} : …{ctx}…"))
    return out


REGLES = {1: "une GRANDEUR s'écrit d'une seule façon sur son écran (mêmes décimales, même symbole, même unité)",
          2: "un SYMBOLE porte son indice partout où l'œil le lit, hors des dessins",
          3: "un RÉSULTAT ne porte pas les décimales d'une saisie (hors terme d'une formule, hors résultat repris dans la suivante)",
          4: "un nombre d'au moins quatre chiffres a l'espace de ses milliers partout où l'œil le lit, dessins compris",
          5: "dans un min() ou un max(), les arguments se séparent par « ; » — la virgule est décimale"}


def main(argv) -> int:
    choisis = [a for a in argv if not a.startswith("-")]
    M = RJ.cas_reference()
    modules = [m for m in sorted(M.CAS) if not choisis or m in choisis]
    fautes = collections.defaultdict(dict)                   # {règle: {(module, clé): (nombre, premier contexte)}}
    servies, attendues, ecrans, lectures = set(), set(), 0, 0
    avec_bib = not choisis or "bibliotheques" in choisis
    print(f"=== {len(modules)} modules, chaque pas de chaque cas de référence"
          + (f", chaque rubrique des bibliothèques et {len(ETATS_BIB)} de leurs états" if avec_bib else "") + " ===")

    def reponses():
        for m in modules:
            for cas in M.CAS[m]:
                for i, r in enumerate(RJ.rejouer(m, cas["pas"])[2] or []):
                    yield m, cas["nom"], i, r
        if not avec_bib:
            return
        for bib, mm in RO.BIBLIOTHEQUES.items():
            for rub in importlib.import_module(mm).CLES:
                yield f"bib:{bib}", rub, 0, RJ.req(None, {"action": "consulter", "bibliotheque": bib, "rubrique": rub})
        for bib, rub, prm in ETATS_BIB:
            yield f"bib:{bib}", f"{rub} {prm}", 0, RJ.req(None, {"action": "consulter", "bibliotheque": bib, "rubrique": rub, "params": dict(prm)})
    for module, nom, i, rep in reponses():
        if not isinstance(rep, dict) or not rep.get("ok"):
            continue
        ecrans += 1
        lectures += sum(len(v) for v in RG.ecritures(rep).values())
        for regle, cle, texte in juger(module, rep, RG.saisies(rep.get("etat")), servies, attendues):
            n, premier = fautes[regle].get((module, cle), (0, f"{module} · {nom[:50]} · pas {i} : {texte}"))
            fautes[regle][(module, cle)] = (n + 1, premier)
    print(f"   {ecrans} écrans, {lectures} grandeurs lues (« symbole = valeur unité »)")
    chk("la lecture voit les écrans (au moins une grandeur par écran en moyenne)", ecrans > 0 and lectures > ecrans)
    for regle, titre in REGLES.items():
        f = sorted(fautes[regle].items(), key=lambda x: -x[1][0])
        chk(titre, not f, [f"{len(f)} faute(s), {sum(n for n, _ in (v for _, v in f))} lieu(x)"] + [f"{n} × {t}" for _, (n, t) in f[:40]])
    if not choisis:
        chk("chaque exception NOMMÉE sert encore (une exception qui ne sert plus sort)", servies >= {e[0] for e in EXCEPTIONS},
            sorted({e[0] for e in EXCEPTIONS} - servies))
        inutiles = sorted(set(EN_ATTENTE) - attendues)
        if EN_ATTENTE:
            print(f"   en attente d'une autre part (la fusion la vide) : {len(EN_ATTENTE)} entrée(s)" + (f", dont {len(inutiles)} ne sert plus : {inutiles}" if inutiles else ""))
    temoins()
    print(f"\nDurée : {time.time() - T0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for k in KO:
        print("   -", k)
    return 1 if KO else 0


def temoins() -> None:
    """La lecture et les cinq règles, sur des écrans d'essai : ce qu'elles voient, ce qu'elles laissent."""
    print("\n=== Les règles, sur des écrans d'essai ===")

    def d(h):
        return sorted(k[0] for k in RG.doubles({"ok": True, "resultat": h}))
    champ = '<div class="row"><label><span class="sym">V<sub>Ed</sub></span></label><div class="field"><input data-chemin="v/V" value="125"><span class="u">kN</span></div></div>'
    vus = {
        "« 125 » dans le champ, « 125,0 » dans l'en-tête": champ + "<div>V<sub>Ed</sub><b>125,0</b><small>kN</small></div>",
        "« V_Ed » et « VEd »": "<p>V<sub>Ed</sub> = 125 kN</p><p>VEd = 125 kN</p>",
        "« kNm » et « kN·m »": "<p>M<sub>x</sub> = 50 kNm</p><p>M<sub>x</sub> = 50 kN·m</p>",
        "« MPa » et « N/mm² »": "<p>f<sub>u</sub> = 360 MPa</p><p>f<sub>u</sub> 360 N/mm²</p>",
        "un tableau et un dessin": "<td>h</td><td>80,0 mm</td>" + "<svg><text>h<tspan font-size='70%' dy='4'></tspan> = 80 mm</text></svg>",
        "« 7860 » et « 7 860 »": "<p>ρ = 7860 kg/m³</p><p>ρ = 7\u202f860 kg/m³</p>",
    }
    for nom, h in vus.items():
        chk(f"règle 1 voit {nom}", bool(d(h)), d(h))
    laisses = {
        "la fin d'une expression (« α_cc · f_ck / γ_c = 1 · 30 / 1,5 »)": "<p>α<sub>cc</sub> · f<sub>ck</sub> / γ<sub>c</sub> = 1 · 30 / 1,5</p><p>γ<sub>c</sub> = 1,0</p>",
        "deux grandeurs séparées par un point médian": "<p>q<sub>h</sub> = 0,50 kN/m · q<sub>v</sub> = 0,50 kN/m</p>",
        "deux arrondis de deux valeurs": "<p>M = 2,98 kN·m</p><p>M = 2,975 kN·m</p>",
        "un mot (« de 1,20 m », « de 1,2 m »)": "<p>de 1,20 m à 2 m</p><p>de 1,2 m à 2 m</p>",
        "une règle (« k = 1 si h_p ≥ … »)": "<p>k = 1 si h<sub>p</sub> ≥ 190 mm</p><p>k = 1,0</p>",
        "l'expression d'une formule avant son résultat": "<p>k = 1 (T ≥ 20 °C) = 1,000</p><p>k = 1,000</p>",
    }
    for nom, h in laisses.items():
        chk(f"règle 1 laisse {nom}", not d(h), d(h))
    b = {t: [x[0] for x in RG.bruts(t)] for t in ("σ_c ≤ fu/(βw·γM2)", "N_Ed ≤ N_b,Rd", "HEA 300 · S355 · C30/37 · M20 · EC3", "vérifiées, arrêts, ex. une dalle",
                                                  "Ø12 e15", "Lcr = 4,00 m", "VEd,1")}
    chk("règle 2 voit « fu », « βw », « γM2 », « Lcr », « VEd,1 » ; elle laisse un symbole indexé, une nuance, un mot, un espacement",
        b["σ_c ≤ fu/(βw·γM2)"] == ["fu", "βw", "γM2"] and b["Lcr = 4,00 m"] == ["Lcr"] and b["VEd,1"] == ["VEd,1"]
        and not (b["N_Ed ≤ N_b,Rd"] or b["HEA 300 · S355 · C30/37 · M20 · EC3"] or b["vérifiées, arrêts, ex. une dalle"] or b["Ø12 e15"]), b)
    dn = [[x[0] for x in RG.deux_notations({"ok": True, "resultat": h})] for h in (
        "<p>M<sub>max</sub> = 3 kN·m</p><p>H = Mmax/Y</p>", "<p>F<sub>T,Rd</sub></p><p>FT,Rd(rangée) ≥ T</p>", "<p>L<sub>2</sub></p><p>L = L2 = 6 m</p>",
        "<p>H<sub>2</sub> = 5 kN</p><p>le hourdis H2, et le reste</p><p>e<sub>t</sub></p>", "<p>e<sub>t</sub> = 5d</p><p>w·(et + p), et = min(e ; 5d)</p>")]
    chk("règle 2 : la garde voit le même symbole avec et sans son indice SANS la liste de l'écran (« Mmax », « FT,Rd(rangée) », « L = L2 ») ; elle "
        "laisse un nom (« le hourdis H2 ») et la conjonction « et »", dn == [["Mmax"], ["FT,Rd"], ["L2"], [], ["et"]], dn)
    con = RG.saisies({"L": 7.2, "p": "12,345"})
    tp = {t: [x[0] for x in RG.trop_precises(t, con)] for t in ("t = 0 + (10,729 − 0) / 0,88 = 12,192 j", "w = 95,0018 kN", "p = 12,345 m", "η = 44,463 / 58,025 = 76,6 %",
                                                                "M_w = 28,331 kN·m | M1 = 28,331 + 88 × 45/10³ = 32,291 kN·m")}
    chk("règle 3 voit « 12,192 j », « 95,0018 », « 32,291 kN·m » ; elle laisse une saisie, un terme, un résultat repris",
        tp["t = 0 + (10,729 − 0) / 0,88 = 12,192 j"] == ["12,192"] and tp["w = 95,0018 kN"] == ["95,0018"] and not tp["p = 12,345 m"]
        and not tp["η = 44,463 / 58,025 = 76,6 %"] and tp["M_w = 28,331 kN·m | M1 = 28,331 + 88 × 45/10³ = 32,291 kN·m"] == ["32,291"], tp)
    ml = {t: [x[0] for x in RG.sans_milliers(t)] for t in ("A_s,max = 0,04 × 1000 × 200 = 8 000 mm²", "f = 0,45 × 10³ × 1100³/(3 × 210000 × 135622)", "H 1100 · Barreaudage",
                                                           "EN 1993-1-8:2005 · DIN 1025/1026 · HEA 1000 · 10/11/2026 · (…, mai 2018) · Ergon 2018 · Panneau 1250×625×18")}
    chk("règle 4 voit « 1000 » d'une formule, « 1100³ », « H 1100 » ; elle laisse une norme, une désignation, une date, une édition",
        [len(v) for v in ml.values()] == [1, 3, 1, 0], ml)
    cl = {t: [t[a:b] for a, b in RG.colles(t)] for t in ("54,679 × 10³ × 42,5/68438 = 58,96", "63,82/1870 + 54,679/105,97", "max(1527 ; 0)/259,2",
                                                         "10/11/2026 · 11/2026 · DIN 1025/1026 · (Clapeyron, 1857) · 0,1234 €/kWh (2025) · 1000×443 · EN 1993-1-1")}
    chk("règle 4 : la garde lit aussi les nombres collés d'une formule SANS la règle de l'écran (« 42,5/68438 », que cette règle prenait pour une date)",
        list(cl.values()) == [["68438"], ["1870"], ["1527"], []], cl)
    vg = {t: len(RG.virgules(t)) for t in ("max(1 017 − 24,5 × 0,45 − 1 004, 515,29 − 24,5 × 0,05 − 369)", "min(l<sub>p</sub>, 2 × min(2 × π × 20,47 ; 4 × 20,47))",
                                           "max(0,4 × (2 + 1), 3)", "max(R_A − P_1 ; R_B − P_2), x = 1,16 m", "x = 1,16 m (cas 1.a, appui A)", "M_max(x, y)")}
    chk("règle 5 voit la virgule entre deux arguments d'un max, d'un min, derrière une parenthèse ; elle laisse « ; », la virgule d'une phrase, celle d'une "
        "autre parenthèse", list(vg.values()) == [1, 1, 1, 0, 0, 0], vg)
    from acier.note_a3 import developpement as DEV  # noqa: PLC0415
    ar = ("max(RA − pp·a' − P1, RB − pp·b' − P2)", "min(lp, n·min(2·π·m, 4·m + 1,25·e))", "min(1 ; 2)", "3 × max(0,0153, 0,083, 0,0381)")
    chk("règle 5 : l'écran sépare les arguments comme la note A3 (commun.arguments = note_a3.developpement._sep), et laisse une virgule hors d'un min ou d'un max",
        [C.arguments(t) for t in ar] == [DEV._sep(t) for t in ar] == ["max(RA − pp·a' − P1 ; RB − pp·b' − P2)", "min(lp ; n·min(2·π·m ; 4·m + 1,25·e))", "min(1 ; 2)",
                                                                      "3 × max(0,0153 ; 0,083 ; 0,0381)"]
        and C.arguments("Mmax(x, y) = f(a, b), x = 1,16 m") == "Mmax(x, y) = f(a, b), x = 1,16 m", [C.arguments(t) for t in ar])
    # les écrivains
    chk("un champ a SES décimales, et le texte les mêmes : « 0,50 » pour 0,5 tapé (nd = 2), « 0,905 » pour 0,905",
        'value="0,50"' in C.num(["q"], 0.5, "kN/m", nd=2) and C.saisie(0.5, 2) == "0,50" and 'value="0,905"' in C.num(["q"], 0.905, "kN/m", nd=2)
        and 'value="0,5"' in C.num(["q"], 0.5, "kN/m"))
    # témoins de mutation : la bande des assemblages, le champ du garde-corps
    from api_web import assemblages as A  # noqa: PLC0415
    from api_web import garde_corps as GC  # noqa: PLC0415
    serv = set()
    vraie, A.effort_saisi = A.effort_saisi, lambda v: C.saisie(float(v or 0), 1)
    r = RJ.req("assemblages", {"action": "nouveau"})
    r = RJ.req("assemblages", {"action": "calculer", "etat": r["etat"]})
    A.effort_saisi = vraie
    f = [x for x in juger("assemblages", r, RG.saisies(r["etat"]), serv, set()) if x[0] == 1]
    chk("témoin de mutation — « V_Ed 125,0 kN » rendu à la bande de l'en-tête des assemblages : la règle 1 le voit", any("VEd" == x[1][0] for x in f), f[:3])
    vraie, C.terme_fx = C.terme_fx, C.symb_math
    from api_web import dalle as DA  # noqa: PLC0415,F401
    r = RJ.req("dalle", {"action": "nouveau"})
    r = RJ.req("dalle", {"action": "calculer", "etat": r["etat"]})
    C.terme_fx = vraie
    f = [x for x in juger("dalle", r, RG.saisies(r["etat"]), serv, set()) if x[0] == 4]
    chk("témoin de mutation — « 0,04 × 1000 × 200 = 8 000 mm² » rendu aux lignes de calcul de la dalle : la règle 4 le voit", bool(f), f[:3])
    vraie, GC._charge = GC._charge, lambda x: C.nb(x)
    r = RJ.req("garde_corps", {"action": "nouveau"})
    r = RJ.req("garde_corps", {"action": "calculer", "etat": r["etat"]})
    GC._charge = vraie
    f = [x for x in juger("garde_corps", r, RG.saisies(r["etat"]), serv, set()) if x[0] == 1]
    chk("témoin de mutation — « q_h 0,5 kN/m » rendu au panneau du garde-corps : la règle 1 le voit", any("qh" == x[1][0] for x in f), f[:3])

    # les trois autres règles : la fonction corrigée de ``commun`` rendue à sa forme d'avant, sur un écran léger
    def rendu(nom, faux, regle, module, reponses):
        vrai = getattr(C, nom)
        setattr(C, nom, faux)
        try:
            return [x for r in reponses() if isinstance(r, dict) and r.get("ok") for x in juger(module, r, RG.saisies(r.get("etat")), serv, set()) if x[0] == regle]
        finally:
            setattr(C, nom, vrai)

    def reference(module, debut):
        return lambda: RJ.rejouer(module, next(c for c in RJ.cas_reference().CAS[module] if c["nom"].startswith(debut))["pas"])[2] or []
    neuve = RJ.req("corniere", {"action": "nouveau"})["etat"]
    f = rendu("indices", lambda s, autres=(): s or "", 2, "corniere", lambda: [RJ.req("corniere", {"action": "calculer", "etat": neuve})])
    chk("témoin de mutation — « Mmax » rendu aux lignes de calcul de la cornière, à côté de M_max : la règle 2 le voit", any("Mmax" in x[1][0] for x in f), f[:3])
    f = rendu("dec_resultat", lambda x, nd: nd, 3, "armatures", reference("armatures", "barres, Ø20 imposé"))
    chk("témoin de mutation — « M = 3 × 6,321 = 18,964 kg/m » rendu à la fenêtre des armatures : la règle 3 le voit", any("18,964" in x[2] for x in f), f[:3])
    f = rendu("arguments", lambda s: s or "", 5, "soudures", reference("soudures", "C1 en ELS"))
    chk("témoin de mutation — « max(σ⊥, 0) » rendu à la fenêtre des soudures : la règle 5 le voit", bool(f), f[:3])

    # les bibliothèques : leur écrivain de champ d'avant (sans milliers, deux décimales), leurs avertissements sans indices
    def biblio(rub, **prm):
        return lambda: [RJ.req(None, {"action": "consulter", "bibliotheque": "beton", "rubrique": rub, "params": prm})]
    chk("le champ d'une bibliothèque montre la valeur gardée, comme celui d'un module : « 1 250 », « 6,005 » (avant : « 1250 », « 6,01 ») ; « 6,00 » pour 6 (nd = 2)",
        [C.valeur_champ(x, nd=nd) for x, nd in ((1250.0, 0), (6.005, 0), (6, 2), (-1100.5, 0), (None, 0))] == ["1\u202f250", "6,005", "6,00", "-1\u202f100,5", ""])
    chk("un symbole déjà indexé dont l'indice commence par un chiffre reste entier : « M_0Ed,fi » (avant : « M_0E_d,fi »)",
        C.phrase("e = M_0Ed,fi / N_0Ed,fi ≤ e_max") == "e = M<sub>0Ed,fi</sub> / N<sub>0Ed,fi</sub> ≤ e<sub>max</sub>", C.phrase("e = M_0Ed,fi / N_0Ed,fi ≤ e_max"))
    f = rendu("valeur_champ", lambda v, dec=3, entier=False, nd=0: "" if v is None else C.nb(v, 2), 4, "bib:beton",
              biblio("enrobages", element="poutre", b="1250", feu="R120"))
    chk("témoin de mutation — « 1250 mm » rendu au champ d'une bibliothèque : la règle 4 le voit", any("1250" in x[2] for x in f), f[:3])
    f = rendu("phrase", C.esc, 2, "bib:beton", biblio("enrobages", element="voile", feu="R120"))
    chk("témoin de mutation — « N_Ed,fi / N_Rd » rendu sans indices aux avertissements du feu : la règle 2 le voit", any("N_Ed,fi" in x[2] for x in f), f[:3])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
