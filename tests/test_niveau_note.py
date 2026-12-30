# -*- coding: utf-8 -*-
"""Le niveau d'une NOTE de plusieurs éléments est le PIRE des leurs (second audit du 23/12/2026, CROI-02 ; décision du
24/12/2026 : une seule fonction, ``api_web.commun.pire_niveau``, lue par tous les modules ; docs/site/MODULES_SITE.md § 3).

Le défaut : aux Assemblages, au Plancher et aux Soudures, un élément « Calcul impossible », « À compléter » ou « À vérifier »
était écarté du résumé ; la note restait « Conforme 80 % », en vert, à l'accueil, dans la liste des notes et au téléphone. Au
Plancher, l'en-tête du PC disait l'état du seul cas ouvert. Le même défaut avait été corrigé le 28/11/2026 au Flambement (FC-02) et
au Garde-corps (GC-E17) seulement : chaque module écrivait son ordre.

Ce qui fait foi, sans recalcul : la RELATION. Un élément seul a un niveau (celui de sa note d'un élément) ; une note de deux
éléments a le pire des deux dans l'ordre

    x impossible · c à compléter · r non conforme · n données incomplètes · v à vérifier · f 95 à 100 % · p conforme · i consultation

quel que soit l'ordre des éléments et celui qui est ouvert. Elle est balayée sur tous les modules à plusieurs éléments, toutes les
paires d'états de niveaux différents, par les saisies de l'écran (``modifier``).

1. l'ordre : il couvre tous les états de l'écran, une fois chacun ; celui du moteur des soudures en est un extrait ; aucun
   module n'en écrit un autre ;
2. les états du constat (Assemblages, Plancher), et celui que la relation a trouvé en plus (Soudures : un cas sans pièce) ;
3. la relation, module par module ;
4. ce que la page en fait : la pastille d'une note sans verdict dit son état, pas le taux d'un autre élément (les niveaux de
   js/notes.js sont liés ici, la fonction est jouée par tests/test_site_js.py).

MUTATIONS (24/12/2026, dans une copie) : l'ancien ``resume_note`` des Assemblages, du Plancher, l'ancien en-tête du Plancher,
l'ancien résumé des Soudures, « v » avant « x » dans ``GRAVITE``, « c » retiré de js/notes.js : chacune fait rougir.

    /usr/bin/python3.12 tests/test_niveau_note.py [module…]
"""
import copy
import glob
import html
import itertools
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.chdir(RACINE)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from acier.soudures import controles as CT  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import registre as RG  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:600]}"))


VERTS = ("p", "f")
# la note neuve, rendue calculable quand elle ne l'est pas (garde-corps : sa charge ponctuelle en tête posée)
DEPART = {"garde_corps": [("charges/Q", "0,1")], "soudures": [("prereglage", "rectangle"), ("efforts/Vy", "40")],
          "saf": [(f"reactions/0/P/{i}", "150") for i in range(4)], "flambement": [("N", "400")],
          "poutre": [("b", "30"), ("h", "60"), ("sections/0/M_inf", "40"), ("sections/0/V", "50")],
          "dalle": [("sections/0/My_inf", "10"), ("sections/0/V", "20")]}
# un élément par NIVEAU : les saisies qui y mènent depuis la note neuve
ACIER_HORS_TABLE = [("v/profil_P", "Personnalisé"), ("v/hP_u", "900"), ("v/bP_u", "400"), ("v/twP_u", "260"), ("v/tfP_u", "260"), ("v/rP_u", "20")]
ETATS = {
    "assemblages": {"p": [], "f": [("v/V_Ed", "150")], "v": [("v/V_Ed", "-60")], "r": [("v/V_Ed", "400")], "x": ACIER_HORS_TABLE,
                    "c": [("v/profil_P", "Personnalisé"), ("v/hP_u", "")]},
    "plancher": {"p": [], "f": [("plancher/q_presentes", "1,8")], "r": [("charges/+", "lineaire")],
                 "c": [("plancher/hourdis/type_cat", "Hourdis générique 200 · à renseigner")]},
    "garde_corps": {"p": [], "f": [("charges/Qr", "0,62")], "v": [("charges/Q", "0")], "r": [("charges/Qr", "1")], "x": [("fixation/soudure/a", "2")]},
    "soudures": {"p": [], "v": [("referentiel/edition", "2024")], "r": [("efforts/Vy", "400")], "x": [("a", "100")], "c": [("prereglage", "profile")]},
    "flambement": {"p": [], "f": [("famille", "CHS")], "r": [("N", "5000")], "x": [("famille", "HL"), ("profil", "HL 920x970")]},
    "bois": {"p": [], "f": [("L", "4,8")], "r": [("charges/Q", "16")]},
    "corniere": {"p": [], "f": [("R", "40")], "r": [("R", "700")]},
    "fondation_grue": {"v": [], "r": [("charges/cas/1/B", "15520")], "f": [("type", "diagonales8")], "p": [("type", "cadre4")]},
    "profil": {"v": [], "p": [("cas/1/N", "1,2")], "r": [("maintiens/0/-", "1")], "n": [("mode", "efforts")]},
    "poutre": {"f": [], "p": [("sections/0/V", "0")], "r": [("sections/0/V", "1000")], "n": [("sections/+", "1")],
               "v": [("sections/0/V", "20"), ("sections/0/sup/0/n", "1"), ("sections/0/sup/+", "1")]},
    "dalle": {"p": [], "r": [("h", "6")], "n": [("sections/+", "1")]},
    "saf": {"p": [], "r": [("armatures/inf/x/e", "250")], "x": [("grue/plots/type", "prefabrique")], "n": [("reactions/0/-", "1")],
            "v": [("options/maille", "0,25")]},
    "sol": {"i": [], "x": [("D", "20")]},
    "age": {"i": [], "p": [("objectifs/0/age", "20")], "f": [("objectifs/0/age", "12")], "r": [("objectifs/0/age", "1")]},
}
# les modules à plusieurs éléments qui ne vérifient rien (« Consultation », aucun vert à perdre)
CONSULTATIONS = ("armatures", "catalogue", "donnees_beton", "enrobage", "prix_grues", "taux")


def texte(h):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h or ""))).strip()


def saisir(M, etat, saisies):
    """``etat`` après des saisies de l'écran ; une saisie refusée arrête l'essai (l'état ne serait pas celui qu'on croit)."""
    for chemin, valeur in saisies:
        message = M.modifier(etat, chemin.split("/"), valeur)
        if message and not isinstance(message, C.Info):
            raise ValueError(f"{chemin} = {valeur!r} refusé : {message}")
    return etat


def liste(M):
    """La clé de l'état qui porte les éléments de la note : celle que « ajouter » allonge."""
    e = M.nouvel_etat()
    avant = {k: len(v) for k, v in e.items() if isinstance(v, list)}
    M.gerer_elements(e, "ajouter", None)
    return next(k for k, v in e.items() if isinstance(v, list) and len(v) == avant.get(k, 0) + 1)


def rendre(M, etat):
    """La réponse de l'écran pour un état relu comme une note enregistrée (sans les étoiles du garde-corps, longues à chercher)."""
    etat = M.normaliser(json.loads(json.dumps(etat)))
    return M.resultat(etat, False) if M.MODULE == "garde_corps" else M.resultat(etat)


# ====================================================================== 1. l'ordre
print("=== 1. L'ordre des niveaux, écrit une fois ===")
chk("l'ordre couvre chaque état de l'écran (commun.STATUTS), une fois", sorted(C.GRAVITE) == sorted(C.STATUTS), C.GRAVITE)
chk("les états verts viennent après tout ce qui n'est pas conforme ; une consultation ne dit rien d'une note qui vérifie",
    C.GRAVITE[-3:] == ("f", "p", "i") and C.pire_niveau("pfv") == "v" and C.pire_niveau("ip") == "p" and C.pire_niveau(["p"]) == "p"
    and C.pire_niveau(x for x in "prvcx") == "x", C.GRAVITE)
from api_web import soudures as SOUDURES  # noqa: E402
moteur = [SOUDURES.SR.NIVEAUX_STATUT[s] for s in CT.GRAVITE if s in SOUDURES.SR.NIVEAUX_STATUT]
chk("le moteur des soudures range ses statuts (controles.GRAVITE) dans le même ordre", moteur == [n for n in C.GRAVITE if n in moteur], moteur)
_ORDRE = re.compile(r'\bfor \w+ in \((?:"[xcrnvfpi]"(?:, )?){2,}\)|\{"[xcrnvfpi]": 0, "[xcrnvfpi]": 1')
propres = [(os.path.basename(f), i) for f in sorted(glob.glob(os.path.join(RACINE, "api_web", "*.py"))) if not f.endswith("commun.py")
           for i, l in enumerate(open(f, encoding="utf-8"), 1) if _ORDRE.search(l)]
chk("aucun module n'écrit son propre ordre des niveaux (tous lisent C.pire_niveau)", not propres, propres)

# ====================================================================== 2. les états du constat
print("\n=== 2. Les états du constat ===")


def paire(module, seconde, ouvert):
    """La note neuve du module, un second élément avec ses ``saisies``, l'élément ``ouvert`` (0 ou 1)."""
    M = RG.module(module)
    e = saisir(M, M.nouvel_etat(), DEPART.get(module, []))
    M.gerer_elements(e, "ajouter", None)
    saisir(M, e, seconde)
    M.gerer_elements(e, "activer", ouvert)
    r = rendre(M, e)
    return r["resume"], texte(r["statut_html"])


for module, quoi, seconde, statut, nom in (
        ("assemblages", "A1 80 %, A2 V_Ed = −60 kN", ETATS["assemblages"]["v"], "À vérifier", "A2"),
        ("assemblages", "A1 80 %, A2 en profilé Personnalisé d'âme et semelles de 260 mm", ACIER_HORS_TABLE, "Calcul impossible", "A2"),
        ("plancher", "C1 80 %, C2 « Hourdis générique 200 · à renseigner »", ETATS["plancher"]["c"], "À compléter", "C2"),
        ("plancher", "C1 80 %, C2 une charge linéaire (non conforme)", ETATS["plancher"]["r"], "Non conforme", "C2")):
    vus = [paire(module, seconde, k) for k in (0, 1)]
    chk(f"{module} · {quoi} : la note est « {statut} », résumé et en-tête, l'un ou l'autre ouvert (avant : « Conforme » 80 %, vert), et nomme {nom}",
        all(r["statut"] == statut and r["niveau"] not in VERTS and tete == statut and r["gouvernant"].startswith(nom) for r, tete in vus), vus)
r, _ = paire("assemblages", ETATS["assemblages"]["x"], 0)
chk("assemblages · le taux du résumé reste celui de l'assemblage le plus chargé (80)", r["taux"] == 80, r)
from api_web import plancher as PL  # noqa: E402
e_pl = PL.nouvel_etat()
bon = PL._calculer(e_pl, e_pl["cas"][0])["res"]
e_pl["cas"].append(copy.deepcopy(e_pl["cas"][0]))
r = PL.resume_note(e_pl, [bon, {"statut": None}])
chk("plancher · un cas sans résultat (« Donnée manquante », « Calcul impossible ») : la note est « Calcul impossible »",
    r["niveau"] == "x" and r["statut"] == "Calcul impossible" and r["taux"] == 80, r)
e_pl = PL.exemple("dalle")
saisir(PL, e_pl, [("plancher/type", "predalle"), ("plancher/predalle/portee_etayee", "4,2"), ("plancher/predalle/joints_armes", False),
                  *[(f"charges/0/P/{k}", "4") for k in range(4)]])
PL.gerer_elements(e_pl, "ajouter", None)
vus = []
for k in (0, 1):
    PL.gerer_elements(e_pl, "activer", k)
    vus.append(texte(rendre(PL, e_pl)["statut_html"]))
chk("plancher · un cas « étais en place » (l'attention d'une hypothèse) garde « Conforme, attention » dans l'en-tête d'une note de deux cas",
    vus == ["Conforme, attention"] * 2, vus)
for charge, statut in (([], "Pièce à choisir"), ([("prereglage", "rectangle")], "Charge à poser")):
    vus = [paire("soudures", charge, k)[0] for k in (0, 1)]
    chk(f"soudures · S1 conforme, S2 neuf (« {statut} ») : la note le dit et nomme S2 (avant : « Conforme » 18 %, vert)",
        all(r["statut"] == statut and r["niveau"] == "c" and r["taux"] is None and r["gouvernant"] == "S2" for r in vus), vus)

# ====================================================================== 3. la relation, module par module
print("\n=== 3. La note de deux éléments a le pire de leurs niveaux : tous les modules, toutes les paires, les deux ordres ===")
a_plusieurs = [m for m in RG.cles() if hasattr(RG.module(m), "gerer_elements")]
chk("chaque module à plusieurs éléments est balayé ou nommé « consultation »", sorted(a_plusieurs) == sorted([*ETATS, *CONSULTATIONS]),
    set(a_plusieurs) ^ {*ETATS, *CONSULTATIONS})
for module in [m for m in ETATS if len(sys.argv) < 2 or m in sys.argv[1:]]:
    M = RG.module(module)
    cle = liste(M)
    depart = saisir(M, M.nouvel_etat(), DEPART.get(module, []))
    seuls = {}
    for attendu, saisies in ETATS[module].items():
        e = saisir(M, copy.deepcopy(depart), saisies)
        seuls[attendu] = (e[cle][0], rendre(M, e)["resume"]["niveau"])
    faux = {k: n for k, (_, n) in seuls.items() if n != k}
    chk(f"{module} · un élément par niveau ({' '.join(seuls)})", not faux, faux)
    fautes, n = [], 0
    for (a, (el_a, n_a)), (b, (el_b, n_b)) in itertools.permutations(seuls.items(), 2):
        for ouvert in (0, 1):
            r = rendre(M, {**copy.deepcopy(depart), cle: [copy.deepcopy(el_a), copy.deepcopy(el_b)], "actif": ouvert})
            pire, resume, tete = C.pire_niveau((n_a, n_b)), r["resume"], texte(r["statut_html"])
            n += 1
            if resume["niveau"] != pire or (tete and tete != C.STATUTS[pire][1]):
                fautes.append((a, b, "ouvert", ouvert + 1, "attendu", pire, "résumé", resume["niveau"], resume["statut"], "en-tête", tete))
    chk(f"{module} · {n} notes de deux éléments : le résumé et l'en-tête ont le pire des deux niveaux", n >= 4 and not fautes, (len(fautes), fautes[:4]))
for module in [m for m in CONSULTATIONS if len(sys.argv) < 2 or m in sys.argv[1:]]:
    M = RG.module(module)
    niv = M.resultat(M.nouvel_etat())["resume"]["niveau"]
    chk(f"{module} · une consultation : pas de verdict", niv == "i", niv)

# ====================================================================== 4. la page
print("\n=== 4. La pastille d'une note sans verdict dit son état ===")
notes_js = open(os.path.join(RACINE, "site", "web", "js", "notes.js"), encoding="utf-8").read()
lus = dict(re.findall(r'(\w): "([^"]*)"', next(iter(re.findall(r"const SANS_VERDICT = \{(.*?)\};", notes_js)), "")))
chk("js/notes.js : les niveaux sans verdict (« x », « c », « n ») sont ceux de l'écran moins les verdicts (p, f, v, r) et la consultation ; leurs "
    "formes courtes sont celles de l'écran (STATUTS_COURTS)",
    sorted(lus) == sorted(set(C.STATUTS) - set("pfvri")) and all(lus[k] == t for k, t in C.STATUTS_COURTS.items() if k in lus), lus)
for f in ("accueil.js", "vues_bureau.js", "etabli.js"):
    chk(f"js/{f} : la pastille d'une note passe par N.etatSansVerdict", "N.etatSansVerdict(" in open(os.path.join(RACINE, "site", "web", "js", f), encoding="utf-8").read())
harnais = open(os.path.join(RACINE, "site", "web", "verifier_site.js"), encoding="utf-8").read()
essayee = re.findall(r"const PASTILLE_D_ETAT = '([^']+)';", harnais)
chk("verifier_site.js : la pastille d'état mesurée dans la page des projets est la plus longue des formes courtes de js/notes.js",
    lus and essayee == [max(lus.values(), key=len)], (essayee, lus))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
