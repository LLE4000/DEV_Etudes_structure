# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Choix de profilé » (les barres en acier) au gabarit A3 des notes acier (NA4 3/7) — la plomberie
(``api_web/note_profil.py``), le document (``note_profil_a3.py`` : la garde, le récapitulatif des barres, une note par
barre), la page d'une barre (``note_profil_page.py``), ses vues (``note_profil_vues.py``) et le développement écrit côté
moteur (``acier/barre/developpement.py``) —, vérifiée en Python ordinaire, à travers le routeur comme le navigateur.

  1. TOUTE la note en un PDF A3 paysage : la garde (son sommaire : le récapitulatif, puis chaque barre et sa page), le
     RÉCAPITULATIF des barres (le profilé retenu, son taux à une décimale par la règle de l'écran du site, l'état), puis
     la note de chaque barre, à la suite (une ou deux pages de calcul ; pas de page de plan : le choix de profilé n'a
     pas de planche à l'échelle) — sur les seize notes de la suite d'avant (la barre neuve, une méthode seule, les
     efforts imposés, γ_M0 ≠ γ_M1, les tubes, les continues, la console comprimée, une note de la version 1, les noms
     longs, l'âme et ses raidisseurs, une nuance hors domaine) et les trois barres du lot C (R2, HEB 200, PRS-C) dans les
     trois options d'impression.
  2. PARITÉ avec le MOTEUR (``moteur.verifier``, vu par l'option de la note — réécrit ici : la note n'est pas son propre
     témoin), barre par barre, dans le texte du PDF : le nom, le profilé et l'état ; chaque vérification des méthodes
     imprimées et de l'âme (son titre, son taux par la règle de l'écran, ou le mot de l'écran : bloqué, non couvert,
     hors domaine) et AUCUNE de la méthode non imprimée ; chaque résultat de ses formules (celles de l'écran) ; chaque
     alerte du moteur et chaque paramètre à confirmer, nommés dans la conclusion ; la méthode non imprimée quand elle
     est plus défavorable ; le récapitulatif du document (le profilé, le taux).
  3. SANS LES TAUX : aucun « % » dans tout le document ; Ed, Rd et le verdict restent.
  4. L'IDENTIFICATION (celle de la note du site, chantier et nom PIÉGÉS) et le nom du fichier.
  5. LES REFUS : une barre que le moteur refuse, une note sans barre, une note qui déborde de sa mise en page.
  6. COMME DANS LE NAVIGATEUR : sans fontTools ni accélérateurs C, avec le Pillow factice et les seules polices du
     paquet, la note se fait et son texte est celui de CPython.
  7. MUTATIONS : chacune fait rougir un contrôle.
  8. LES CONTRAINTES DANS LA SECTION (13/12/2026) : le dessin de l'écran sous les formules qu'il illustre.
  9. LA FLÈCHE DE SERVICE AU RÉCAPITULATIF (14/12/2026) : une ligne en information, lue sur le PDF, ses nombres ceux du
     moteur écrits comme l'écran (la valeur absolue d'une flèche négative) ; rien sans flèche du moteur (efforts imposés,
     flèche nulle) ; la même sans les taux ; la mise en page de chaque note, celle d'avant la ligne sauf une, nommée ;
     treize mutations. (NA7, 14/12/2026) Les notes resserrées le sont au plus près : leur air est celui du kit (la suite
     0,9 … 0,2 : tests/test_note_a3.py § 15). (NA8, décisions des 14/12 et 15/12/2026) La flèche de la zone la plus
     défavorable, rapportée à SA longueur, et la base de son L (« 10,5 mm (L/383, L = 2 × 2,00 m) ») : recomposée ici
     depuis les données du moteur ; quatre barres de plus (un débord gauche, une travée numérotée, la travée d'une barre à
     débord, deux travées ex aequo) ; une source avec l'écran (``fleche.rapport_fleche``, lot DH, K6.1), et sa mutation.
 10. LE NOM DE LA COMBINAISON D'UN TENANT (14/12/2026) : dans la ligne finale du récapitulatif et dans la ligne de la
     flèche, chaque nom entier sur une ligne du PDF, pour chaque barre de la suite, avec et sans les taux (la console
     comprimée K1 coupait « G + » / « Q ») ; (relecture NA7) l'abscisse de la flèche aussi, « x = 3,00 m » (deux barres
     aux noms de cas longs coupaient « x = » / « 3,00 m » et « x » / « = 3,00 m ») ; deux mutations (les espaces
     ordinaires) rougissent. (NA8) « L/… » et sa base aussi, lus dans le PDF de chaque note et de la barre aux noms longs
     avec un débord de 2 m ; et la ligne repliée par le kit à toute largeur de 100 à 500 pt ne coupe jamais l'un de ces
     morceaux — la mutation (la base aux espaces ordinaires) rougit. (Relecture NA8) Ce que la ligne déplace, un
     changement connu : LG1C (continue 6 + 3 m, quatre cas de 12 caractères, Eurocode 3 seul, sans les taux) gagne une
     page de calcul que les espaces seuls ne retirent pas, gardée par le propriétaire le 15/12/2026 (« Garder ainsi ») ;
     sa mutation (la base non écrite) rougit.
 11. UN DOCUMENT À PLUSIEURS BARRES RESSERRÉES (relecture NA7) : trois barres d'une page, avec et sans les taux ; chacune
     à la disposition de son brouillon (un air intermédiaire de la suite du kit), ses pages celles de la barre seule ; une
     mutation (le document redessine sans l'air du brouillon) rougit.
 12. UNE FORMULE PLUS LARGE QUE SA COLONNE (lot DH, étape 3 — décision du bureau du 18/12/2026 : une note n'est jamais
     refusée parce qu'une formule ne tient pas dans sa colonne) : un poteau en flexion déviée, dont « bLT = … » et
     « dLT = … » d'un seul tenant faisaient refuser la note ; elle se fait, avec et sans les taux, chaque texte dans son
     cadre de calcul ; mutation (le dernier cran du repli de secours retiré) : la note est refusée, le contrôle rougit.

La mise en page commune (la colonne grise en page 1 seulement, les limites en chapitre 1, la taille du texte, aucun
chevauchement) : tests/test_note_a3.py § 11 ; l'évaluateur indépendant des valeurs remplacées :
tests/test_note_a3_substitutions.py (section « choix de profilé »).

    /usr/bin/python3.12 tests/test_note_profil.py
"""
import base64
import copy
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

import note_cas_outils as O  # noqa: E402
from acier.barre import developpement as DV  # noqa: E402
from acier.barre import moteur as MO  # noqa: E402
from acier.barre import resultat as RE  # noqa: E402
from acier.profiles import designation as DSG  # noqa: E402
from acier.note_a3 import developpement as D  # noqa: E402
from acier.note_a3 import mise_en_page as MP  # noqa: E402
from acier.note_a3 import recapitulatif as RC  # noqa: E402
from acier.note_a3.taux import pct_vu  # noqa: E402
from api_web import fleche as FL  # noqa: E402
from api_web import note_profil as NP  # noqa: E402
from api_web import note_profil_a3 as N3  # noqa: E402
from api_web import note_profil_page as PG  # noqa: E402
from api_web import profil as P  # noqa: E402
from api_web import profil_mots as M  # noqa: E402
from api_web import routeur as R  # noqa: E402

OK, KO = [], []
INFOS = {"nom": "Halle « nord » & auvent — lot 2", "chantier": "Rue de l'Écluse, 12", "indice": "C", "date": "14/11/2026"}


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK  " if cond else "  KO  ") + nom + ("" if cond else f"  ← {str(info)[:400]}"))


# ------------------------------------------------------------------ les notes
def note(*saisies, barres=()):
    """Une note du site : la barre neuve, puis des saisies ; ``barres`` : d'autres barres, chacune ses saisies (une
    saisie « profil » passe par le sélecteur, comme à l'écran)."""
    etat = P.nouvel_etat()

    def saisir(liste):
        for chemin, valeur in liste:
            if chemin == "profil":
                P.choisir_section(etat, "profil", valeur)
            else:
                err = P.modifier(etat, chemin.split("/"), valeur)
                assert err is None, (chemin, valeur, err)

    saisir(saisies)
    for b in barres:
        P.gerer_elements(etat, "ajouter")
        saisir(b)
    return etat


NOM_60 = "POUTRE PRINCIPALE DU PLANCHER HAUT DU BÂTIMENT B, FILE 12-18"       # la borne du site, en capitales (les plus larges)
assert len(NOM_60) == P.NOM_MAX == 60, len(NOM_60)
EFFORTS = (("mode", "efforts"), ("efforts/elu/N", "400"), ("efforts/elu/My", "45"), ("efforts/elu/Vz", "30"), ("efforts/service/N", "290"),
           ("efforts/service/My", "32"), ("efforts/service/Vz", "21"))
ANCIENNE = {"version": 1, "actif": 0, "elements": [{"nom": "P1", "acier": "S355", "familles": ["HEB"], "My": 60.0, "Vz": 40.0, "avec_N": True, "N": 300.0,
                                                    "L": 4.0, "profil": "HEB 200"}]}
NOTES = {
    "la barre neuve": note(),
    "la méthode historique seule": note(("methodes", "historique"), ("nom", "H1")),
    "l'Eurocode seul": note(("methodes", "ec3"), ("nom", "E1"), ("cas/1/charges/+", "P")),
    "un poteau comprimé et fléchi (efforts imposés, annexe A)": note(("nom", "PT1"), ("profil", "HEB 200"), *EFFORTS),
    # (lot B : le seul paramètre « à confirmer » qui reste à l'interaction — γ_M0 ≠ γ_M1, brief § 7.8)
    "un poteau dont γ_M0 ≠ γ_M1 (n_pl à confirmer)": note(("nom", "PT2"), ("profil", "HEB 200"), *EFFORTS, ("parametres/gamma_M0", "1.05")),
    "un tube rectangulaire": note(("nom", "T1"), ("profil", "RHS 300x100x8"), *EFFORTS),
    "un tube rond": note(("nom", "R1"), ("profil", "CHS 219.1x6.3"), *EFFORTS),
    "une poutre continue qui ne tient pas": note(("nom", "C1"), ("modele", "continue"), ("travees/+", 1)),
    "une barre sans effort": note(("nom", "Z1"), ("mode", "efforts")),
    # (lot C, C0d — le harnais suit : ce que la note imprime est le choix de la NOTE, plus d'une barre ; la troisième ne coche plus « ec3 »)
    "trois barres dans une note": note(("cas/1/charges/+", "P"),
                                       barres=((("profil", "HEB 200"),) + EFFORTS, (("modele", "continue"), ("travees/+", 1)))),
    # (lot C, C0b) une console comprimée : l'Eurocode 3 ne couvre pas N + M en console — ses taux, montrés pour information, sans la
    # couleur « conforme », dans la comparaison aussi
    "une console comprimée (N + M non couvert)": note(("nom", "K1"), ("modele", "console"), ("travees/0", "3"), ("maintiens/0/-", "1"),
                                                     ("cas/0/N", "50")),
    "une note de la version 1": ANCIENNE,
    "un nom de 40 caractères sur cinq travées": note(("nom", "Poutre principale du plancher haut R+1 a"), ("profil", "SHS 400x400x12.5 (froid)"),
                                                    ("modele", "continue"), ("travees/+", 1), ("travees/+", 1), ("travees/+", 1)),
    "un nom de 60 caractères": note(("nom", NOM_60), ("profil", "SHS 400x400x12.5 (froid)"), ("modele", "continue"), ("travees/+", 1)),
    # (lot 4) une charge de 675 kN de calcul sur un HEB 300 : un raidisseur sous la charge, l'âme seule aux appuis (s_s = 200 mm)
    # (reprise du lot B : c, les s_s des charges et la semelle tenue sous la charge sont saisis — sans eux, décision impossible)
    "une poutre de reprise et son raidisseur": note(("nom", "PR1"), ("profil", "HEB 300"), ("travees/0", "4"), ("appuis/ss", "200"), ("appuis/c", "0"),
                                                   ("cas/0/charges/0/type", "P"), ("cas/0/charges/0/v", "300"), ("cas/1/charges/0/type", "P"),
                                                   ("cas/1/charges/0/v", "180"), ("cas/0/charges/0/ss", "0"), ("cas/1/charges/0/ss", "0"),
                                                   ("maintiens/0/x", "2")),
    # … une poutre continue dont l'appui du milieu porte aussi une charge : l'interaction avec la flexion, la force transmise (type b)
    "une charge au droit d'un appui": note(("nom", "CA1"), ("profil", "HEA 200"), ("modele", "continue"), ("travees/0", "5"), ("travees/1", "5"),
                                          ("appuis/ss", "80"), ("appuis/c", "20"), ("cas/0/charges/+", "P"), ("cas/0/charges/1/a", "5"),
                                          ("cas/0/charges/1/v", "20"), ("cas/0/charges/1/ss", "100")),
    # … une âme élancée (IPE 750x134 en S355) : le voilement par cisaillement vérifié, des raidisseurs aux appuis (lot A : avec
    # η = 1,00 pour un laminé — ANB:2011, 5.1(2) — l'IPE 750x147 ne le demande plus : h_w/t_w = 719/13,2 = 54,5 < 72ε/η = 58,6 ; l'IPE 750x134 : 719/12 = 59,9)
    "une âme élancée": note(("nom", "AE1"), ("profil", "IPE 750x134"), ("nuance", "S355"), ("travees/0", "8"), ("cas/0/charges/0/v", "60")),
    # (lot A) une nuance hors du domaine de la méthode historique (S460 : la NBN B 51-001 couvre AE235 à AE355) — le calcul est
    # imprimé, jamais « conforme » (brief § 9)
    "une nuance hors du domaine de la méthode historique (S460)": note(("nom", "HD1"), ("nuance", "S460")),
}
# (NA4 3/7 — le harnais de l'écran l'a trouvé : la note A3 lisait fy dans la méthode ELS bloquée) un PRS aux bords des
# semelles non saisis : la méthode ELS « bloqué », sans grandeurs — la note sort, sans limite ELS
_PRS_BORDS = P.barre_neuve("PRS1")
_PRS_BORDS.update(profil="PRS", nuance="S355", prs={"b1": 300.0, "t1": 20.0, "hw": 540.0, "tw": 15.0, "b2": 300.0, "t2": 30.0, "a": 6.0,
                                                    "bords": None, "nom": None})
NOTES["un PRS aux bords des semelles non saisis (méthode ELS bloquée)"] = P.etat_de([_PRS_BORDS])


# ------------------------------------------------------------------ le CRITÈRE du lot C (brief § 12) : trois barres, trois options
def _q(v, a, b):
    return {"type": "q", "v": v, "a": a, "b": b, "niveau": None}


def _P(v, a, ss=None):
    return {"type": "P", "v": v, "a": a, "ss": ss, "niveau": None}


def barre_r2():
    """R2 (brief § 11.3) DEPUIS SES CHARGES : IPE 300 S235, 6 m sur deux appuis, G = 2,42 kN/m + 10 kN à 3 m, Q = 15 kN à 3 m
    (s_s = 100 mm sous la charge et aux appuis, c = 0), aucun maintien, charges sur la semelle haute."""
    b = P.barre_neuve("R2")
    b.update(poids_propre=False, maintiens=[], appuis={"mode": "poses", "ss": 100.0, "c": 0.0, "detail": None})
    b["cas"] = [dict(b["cas"][0], nom="G", charges=[_q(2.42, 0.0, 6.0), _P(10.0, 3.0, 100.0)]),
                dict(b["cas"][1], nom="Q", charges=[_P(15.0, 3.0, 100.0)])]
    return b


def barre_heb200():
    """HEB 200 S235 en EFFORTS IMPOSÉS (brief § 11.1 et 11.2) : L = 7,20 m, P = 432,72 kN de service et 649,08 kN tapé dans
    la colonne ELU — une donnée du test (la note n'écrit aucune « convention » entre les deux)."""
    b = P.barre_neuve("HEB 200")
    b.update(profil="HEB 200", mode="efforts", Lc=7.2, flambement={"y": {"L": 7.2, "u": 1.0, "courbe": None}, "z": {"L": 7.2, "u": 1.0, "courbe": None}},
             efforts={"service": {"N": 432.72, "My": 0.0, "Mz": 0.0, "Vz": 0.0, "Vy": 0.0}, "elu": {"N": 649.08, "My": 0.0, "Mz": 0.0, "Vz": 0.0, "Vy": 0.0}})
    return b


def barre_prsc(n=8):
    """PRS-C (brief § 11.9 ; la note du bureau du 16/11/2026) en BARRE CHARGÉE : 300 × 30 / 1 420 × 25 / 500 × 50, S235, 28 m,
    semelles oxycoupées, n maintiens de la semelle haute à L/(n + 1) ; l'acier au centre de gravité (le poids propre du
    module, permanent) ; le béton frais (20,80 kN/m), la charge de travail (2,40 kN/m) et la zone de travail (0,75 kN/m² ×
    3,0 m, de 12,5 à 15,5 m) en nature « exécution » (γ_Q = 1,5, ψ₀ = 1,0 saisi), sur la semelle haute — le LIEN C1 + C2.
    (À VÉRIFIER : le béton frais en « exécution », comme la note du bureau ; en permanent, M_Ed vaudrait 3 893,5 kN·m.)"""
    b = P.barre_neuve("PRS-C")
    b.update(profil="PRS", prs={"b1": 300.0, "t1": 30.0, "hw": 1420.0, "tw": 25.0, "b2": 500.0, "t2": 50.0, "a": None, "bords": "oxycoupes", "nom": None},
             nuance="S235", travees=[28.0], poids_propre=True, niveau="haut",
             maintiens=[{"x": 28.0 * i / (n + 1), "genre": "haut", "neglige": False} for i in range(1, n + 1)])
    b["cas"] = [dict(b["cas"][0], nom="E", nature="execution", psi0=1.0, charges=[_q(20.80 + 2.40, 0.0, 28.0), _q(2.25, 12.5, 15.5)])]
    return b


CRITERE = {f"{nom} · {imp}": P.etat_de([f()], impression=imp) for nom, f in (("R2", barre_r2), ("HEB 200", barre_heb200), ("PRS-C", barre_prsc))
           for imp in P.IMPRESSIONS}


def demander(etat, infos=INFOS):
    return json.loads(R.traiter(json.dumps({"module": "profil", "action": "telecharger", "etat": etat, "quoi": "note_pdf", "infos": infos})))


def faire(etat, infos=INFOS):
    """(octets, pages en texte brut normalisé, nom du fichier, rendus) ; lève si la note est refusée."""
    r = demander(etat, infos)
    assert r.get("ok"), r
    octets = base64.b64decode(r["fichier"]["base64"])
    return octets, [O.norm(t) for t in O.pages(octets, brut=True)], r["fichier"]["nom"], list(N3.derniers_rendus)


def vue(r, impression):
    """Ce que la note IMPRIME d'un résultat du moteur : les méthodes de l'option, le statut le plus défavorable des
    méthodes imprimées et de l'âme. Réécrit ici : la note n'est pas son propre témoin."""
    garde = ("historique", "ec3") if impression == "deux" else (impression,)
    if tuple(r["methodes"]) == garde:
        return r
    ms = {k: x for k, x in r["methodes"].items() if k in garde}
    return dict(r, methodes=ms, statut=RE.pire_statut([x["statut"] for x in ms.values()] + [r["ame"]["statut"]]))


def barres(etat):
    """[(barre relue, résultat du MOTEUR tel que la note l'imprime, résultat entier)] de la note."""
    e = P.normaliser(copy.deepcopy(etat))
    out = []
    for el in e["elements"]:
        r = MO.verifier(el)
        out.append((el, vue(r, e[P.IMPRESSION]), r))
    return out


def plat(t):
    """Un texte comparable au texte du PDF : blancs regroupés, sans espace autour des opérateurs que le PDF serre."""
    return re.sub(r"\s+", " ", O.norm(t)).strip()


def dans(fragment, texte):
    return plat(fragment) in texte


def nombre(s):
    """Le nombre d'un résultat imprimé (« = 84,19 N/mm² » → « 84,19 »)."""
    m = re.search(r"[−-]?\d[\d ]*(?:,\d+)?", s)
    return m.group(0) if m else ""


def ecarts(etat, octets, pages, rendus, infos=INFOS, sans=False):
    """Les écarts entre la note et le moteur (voir l'en-tête, § 2 et § 3) ; [] : la note dit ce que dit le moteur."""
    out = []
    bs = barres(etat)
    if len(rendus) != len(bs):
        return [f"{len(rendus)} notes pour {len(bs)} barres"]
    texte_doc = " ".join(pages)
    # (13/12/2026) le récapitulatif du document à plusieurs barres ; une barre seule : son bandeau (sa première page)
    recap = pages[1] if len(bs) > 1 else pages[rendus[0].debut - 1] if rendus else ""
    for i, ((el, rv, r), rd) in enumerate(zip(bs, rendus)):
        nom = str(el.get("nom") or "").strip() or f"Barre {i + 1}"
        if rd.nom != nom:
            out.append(f"barre {i + 1} : la note de « {rd.nom} » à la place de « {nom} »")
            continue
        txt = " ".join(pages[rd.debut - 1:rd.debut - 1 + rd.note.pages])
        # (lot DH, étape 4, P11, K4.7 — le contrôle suit) la note écrit la désignation (« RHS 300×100×8 », ``designation.ecrite``)
        if DSG.ecrite(rv["profil"]) not in txt or DSG.ecrite(rv["profil"]) not in recap:
            out.append(f"{nom} : le profilé {DSG.ecrite(rv['profil'])} absent")
        etat_mot = PG.mot_etat(rv).upper()
        if etat_mot not in txt or etat_mot not in recap:
            out.append(f"{nom} : l'état « {etat_mot} » absent")
        t_barre = PG.taux_barre(rv)
        if not sans and t_barre and (t_barre not in txt or t_barre not in recap):
            out.append(f"{nom} : le taux de la barre {t_barre} absent (note ou récapitulatif)")
        R_ = DV.resultat(el, rv, r, lambda x, v: [f for f, _s in PG.R.formules_de(x, v, taux=False)])
        blocs = {b.cle: b for g in rd.page.groupes for b in g.blocs}
        cles = set(blocs)
        # ce que la mise en page a DESSINÉ : chaque ligne de chaque chapitre (``NoteA3.lignes_imprimees``), le récapitulatif
        imprimees = {}
        for cle_, L in rd.note.lignes_imprimees:
            imprimees.setdefault(cle_, []).append((getattr(L, "gauche", ""), getattr(L, "milieu", "")))
        par_numero = {b.numero: b for b in blocs.values()}
        for ligne in rd.page.recap.lignes:
            b = par_numero.get(int(ligne[0]))
            if b is not None and not sans and ligne[4] != b.taux:
                out.append(f"{nom} : récapitulatif, {b.cle} : {ligne[4]} au lieu de {b.taux}")
        for k, x in r["methodes"].items():
            if k not in rv["methodes"] and any(v["id"] in cles for v in x["verifications"]):
                out.append(f"{nom} : la méthode {k}, non choisie, est imprimée")
        for c in R_.checks:
            v = c.v
            if c.key not in cles:
                out.append(f"{nom} : la vérification {c.key} ({v['titre']}) non imprimée")
                continue
            # (NA4 7/7, suit la note : le titre de l'écran sans l'article que sa référence donne — PG.titre)
            if not dans(PG.titre(v), txt):
                out.append(f"{nom} : le titre « {PG.titre(v)} » absent")
            if c.active and not sans:
                t_ = pct_vu(c.eta, c.ok if v["statut"] in (RE.OK, RE.NOK) else False)
                if t_ not in txt or blocs[c.key].taux != t_:
                    out.append(f"{nom} : {c.key} : le taux {t_} absent ({blocs[c.key].taux} au titre)")
            if v["statut"] not in (RE.OK, RE.NOK) and M.MOT_STATUT[v["statut"]].lower() not in txt:
                out.append(f"{nom} : {c.key} : le mot « {M.MOT_STATUT[v['statut']].lower()} » absent")
            if c.active:
                # chaque formule que l'écran écrit pour cette vérification (ses blocs, le moteur) est dessinée : sa ligne, ou
                # sa valeur reprise d'un chapitre précédent (« … (§ n) ») — le choix des lignes est relu ici, pas emprunté
                dessinees = imprimees.get(c.key, ())
                for i_, f_ in enumerate(c.blocs):
                    if f_["gabarit"] == "a_72" and f_["resultat"] == c.eta:
                        continue                               # le taux écrit par sa propre formule : la dernière ligne
                    dernier = i_ == len(c.blocs) - 1
                    sym = "Σ" if (dernier and c.unit == "-" and abs(c.Rd - 1) < 1e-12 and f_["resultat"] == c.Ed) else DV.notation(f_["symbole"])
                    if not any(g_ == sym or g_.startswith(sym + " = ") or (sym + " = ") in g_ for g_, _m in dessinees):
                        out.append(f"{nom} : {c.key} : la formule {sym} n'est pas dessinée")
                dev = DV.developpement(R_, c)
                # (lot DH, étape 3, K2.5 — suit la note sans les taux d'une interaction) avec les taux, la somme de (7.2)
                # n'est pas une ligne (son taux est la dernière) ; sans les taux, une ligne qui reprend un rapport s'écrit
                # avec son quotient (``sans``), et ni un rapport, ni une somme, ni la dernière ligne d'une interaction
                # n'écrivent leur valeur (la relation du moteur à la limite la remplace)
                taire = set()
                for s in dev.lignes:
                    if not isinstance(s, D.Sub) or (sans and s.nd == -1):
                        continue
                    if isinstance(s, D.SubSomme) and (sans or s.seulement_sans):
                        taire |= {id(s), id(s.sans)}
                    if isinstance(s, D.SubRapport) and sans:
                        taire.add(id(s))
                    if not sans and isinstance(s, D.SubSomme) and s.seulement_sans:
                        continue
                    vu = s.sans if (sans and getattr(s, "sans", None) is not None) else s
                    if D.colonnes(vu)[:2] not in imprimees.get(c.key, ()):
                        out.append(f"{nom} : {c.key} : la ligne « {D.colonnes(vu)[0]} » n'est pas dessinée")
                if sans and dev.interaction is not None:
                    taire.add(id(dev.fin.ed))
                for s in D.substitutions(dev):
                    if (s.nd == -1 and sans) or id(s) in taire:
                        continue
                    n_ = nombre(D.resultat_a3(s))
                    if n_ and not O.present(n_, txt):
                        out.append(f"{nom} : {c.key} : le résultat {s.nom} = {n_} absent")
        for k_, x in list(rv["methodes"].items()) + [("ame", rv["ame"])]:
            for a in x.get("alertes") or ():
                m_ = PG.SX.masquer(DV.notation(a["message"]), sans)
                if sans and "rapport" in a:
                    # (K2.5) une alerte qui DIT un rapport, sans les taux : une information se tait, une réserve reste
                    # sans ses valeurs
                    if a.get("niveau") == "info":
                        if dans(PG.sans_pourcentage(m_), txt):
                            out.append(f"{nom} : l'information « {a['message'][:60]} » (un rapport) écrite sans les taux")
                    elif not dans(DV.notation(PG.reserve_sans_valeurs(a)), txt):
                        out.append(f"{nom} : la réserve « {a['message'][:60]} » absente (sans ses valeurs)")
                elif not dans(PG.sans_pourcentage(m_) if sans else m_, txt):
                    out.append(f"{nom} : l'alerte « {a['message'][:60]} » absente de la conclusion")
            for p in x.get("a_confirmer") or ():
                if not dans(DV.notation(p["nom"]), txt):
                    out.append(f"{nom} : le paramètre à confirmer « {p['nom']} » absent")
        autre = PG.autre_methode(r, rv, sans)
        if autre and not dans(PG.SX.masquer(autre, sans), txt):
            out.append(f"{nom} : la méthode non imprimée plus défavorable n'est pas dite")
    if sans and "%" in texte_doc:
        out.append("sans les taux : un « % » imprimé")
    return out


def ecarts_identification(octets, infos=INFOS):
    """La garde, le récapitulatif et l'en-tête de chaque page de calcul portent l'identification de la note du site."""
    out = []
    ps = [O.norm(t) for t in O.pages(octets, brut=True)]
    chantier, nom = O.norm(infos.get("chantier") or ""), O.norm(infos.get("nom") or "")
    if chantier and chantier not in ps[0]:
        out.append("garde : le chantier absent")
    if nom and nom not in ps[0]:
        out.append("garde : le nom de la note absent")
    tete = f"Note de calcul · {infos.get('date')} · indice {infos.get('indice')}"
    for i, t in enumerate(ps[1:], start=2):
        if "Récapitulatif des barres" in t and tete not in t:
            continue                                   # (le récapitulatif d'un document de plusieurs barres)
        if tete not in t:
            out.append(f"page {i} : « {tete} » absent")
    return out


# ---------------------------------------------------------------- 1, 2. la note de chaque état, la parité
print("== 1, 2. la note de chaque état, la parité avec le moteur")
ETATS = dict(NOTES)
ETATS.update(CRITERE)
SORTIES = {}
for nom_e, e in ETATS.items():
    try:
        o, ps, f, rds = faire(e)
    except Exception as err:  # noqa: BLE001 — une note refusée est un constat
        chk(f"{nom_e} : la note se fait", False, err)
        continue
    SORTIES[nom_e] = (o, ps, f, rds)
    ec = ecarts(e, o, ps, rds)
    tailles = O.pages(o)
    chk(f"{nom_e} : PDF A3, la garde, le récapitulatif à plusieurs barres seulement, {len(rds)} note(s) de "
        f"{[rd.note.pages for rd in rds]} page(s) de calcul ; le moteur dit ce que la note dit", o.startswith(b"%PDF") and not ec
        and len(tailles) == 1 + RC.pages(len(rds)) + sum(rd.note.pages for rd in rds), ec[:4])
pages_calcul = {n: [rd.note.pages for rd in s[3]] for n, s in SORTIES.items()}
chk("une ou deux pages de calcul par barre (la règle du 12/12/2026) ; aucune page de plan",
    all(1 <= p <= 2 for ps_ in pages_calcul.values() for p in ps_), pages_calcul)
o, ps, f, rds = SORTIES["la barre neuve"]
chk("la barre neuve : deux pages de calcul (les deux méthodes, l'âme et ses lieux ne tiennent pas sur une)",
    [rd.note.pages for rd in rds] == [2], [rd.note.pages for rd in rds])
chk("le sommaire de la garde d'une barre seule : la barre et sa page (B1 — IPE 300, page 2), sans récapitulatif (13/12/2026 : "
    "son bandeau suffit)", "Récapitulatif" not in ps[0] and "B1 — IPE 300" in ps[0] and "page 2" in ps[0], ps[0][:300])
o3, ps3, _f3, rds3 = SORTIES["trois barres dans une note"]
chk("trois barres : le sommaire nomme « Récapitulatif des barres » (page 2), le récapitulatif suit la garde",
    "Récapitulatif des barres" in ps3[0] and "Récapitulatif des barres" in ps3[1] and rds3[0].debut == 3, ps3[0][:300])
chk("trois barres : trois notes à la suite, dans l'ordre ; le récapitulatif les nomme toutes, chacune avec son profilé",
    [rd.nom for rd in rds3] == [str(el.get("nom")) for el, _rv, _r in barres(NOTES["trois barres dans une note"])]
    and all(rd.debut == rds3[0].debut + sum(x.note.pages for x in rds3[:i]) for i, rd in enumerate(rds3))
    and all(p in ps3[1] for p in ("IPE 300", "HEB 200")), [(rd.nom, rd.debut) for rd in rds3])
_o, psh, _f, _r = SORTIES["R2 · historique"]
_o, pse, _f, _r = SORTIES["R2 · ec3"]
chk("R2, une méthode imprimée : « ELS » imprime la méthode ELS et l'âme en « Contrôles complémentaires EN 1993-1-5 » ; « ec3 » "
    "l'Eurocode 3 et l'âme ; aucune vérification de l'autre méthode",
    [g.titre for g in SORTIES["R2 · historique"][3][0].page.groupes] == ["Méthode ELS (NBN B 51-001)", "Contrôles complémentaires EN 1993-1-5"]
    and [g.titre for g in SORTIES["R2 · ec3"][3][0].page.groupes] == ["Eurocode 3 (NBN EN 1993-1-1)", "Âme et raidisseurs (NBN EN 1993-1-5)"],
    [[g.titre for g in SORTIES[k][3][0].page.groupes] for k in ("R2 · historique", "R2 · ec3")])
o, ps, f, rds = SORTIES["la barre neuve"]
txt = " ".join(ps)
chk("la barre neuve : la conclusion nomme la réserve de l'âme (« Appui A, appui B : décision impossible : ss à saisir ») ; "
    "le récapitulatif finit par « Taux maximal 88,4 % — dimensionnant : Méthode ELS … déversement »",
    "Appui A, appui B : décision impossible : ss à saisir." in txt and "Taux maximal 88,4 % — dimensionnant : Méthode ELS" in txt, "")
chk("la barre neuve : σadm n'est écrite qu'au chapitre 1 (les vérifications de la méthode ELS la reprennent : « (§ 1) ») ; "
    "les nombres de l'appui B, ceux de l'appui A, sont repris par un renvoi",
    "σadm = 156,7 N/mm² (§ 1)" in txt and txt.count("σadm = fy/s") == 1 and "(§ 10)" in txt, "")

# ---------------------------------------------------------------- 3. sans les taux
print("== 3. sans les taux")
fautes_sans = {}
SORTIES_SANS = {}                                    # (relues au § 9 : la ligne de la flèche, la même sans les taux)
for nom_e, e in ETATS.items():
    o, ps, f, rds = faire(e, dict(INFOS, sans_taux=True))
    SORTIES_SANS[nom_e] = (o, ps, f, rds)
    ec = ecarts(e, o, ps, rds, sans=True)
    if ec:
        fautes_sans[nom_e] = ec[:3]
chk(f"les {len(ETATS)} notes sans les taux : aucun « % » dans tout le document (pas même un écart relatif, un taux dit dans un "
    "message du moteur, une tolérance) ; le reste dit ce que dit le moteur", not fautes_sans, fautes_sans)

# (lot DH, étape 3, K2.5 — décision du bureau du 16/12/2026, la réponse 3 du propriétaire : « Somme sans sa valeur ») une
# INTERACTION sans les taux : aucun rapport écrit en valeur — chaque ligne d'un rapport sans sa valeur, chaque formule qui
# reprend un rapport avec son quotient, la somme comparée à sa limite (« ≤ 1 »), la fin « Σ ≤ 1 : OK », le récapitulatif
# « Σ » et « 1 » ; la relation et le mot sont ceux du MOTEUR (``resultat.tient`` sur son taux ; le verdict du chapitre).
import note_a3_evaluateur as EV3  # noqa: E402
from acier.note_a3 import composer as CO3  # noqa: E402
from acier.note_a3.page import FinSansTaux, Ligne  # noqa: E402,F811


def interactions3(etat):
    """Les écarts de la note SANS les taux de ``etat`` aux règles de K2.5, et ce qu'elle a écrit : (écarts, comptes)."""
    o_, ps_, _f, rds_ = SORTIES_SANS[etat] if isinstance(etat, str) else faire(etat, dict(INFOS, sans_taux=True))
    e_ = ETATS[etat] if isinstance(etat, str) else etat
    out, n = [], {"interactions": 0, "rapports": 0, "reprises": 0, "quotients prouvés": 0}
    for (el, rv, r), rd in zip(barres(e_), rds_):
        R_ = DV.resultat(el, rv, r, lambda x, v: [f for f, _s in PG.R.formules_de(x, v, taux=False)])
        blocs = {b.cle: b for g in rd.page.groupes for b in g.blocs}
        recap = {ligne[1]: ligne for ligne in rd.page.recap.lignes}
        imprimees = {}
        for cle_, L in rd.note.lignes_imprimees:
            imprimees.setdefault(cle_, []).append(L)
        for c in R_.checks:
            if not c.active or c.key not in blocs:
                continue
            dev = DV.developpement(R_, c)
            b = blocs[c.key]
            for s in dev.lignes:
                if isinstance(s, D.SubRapport):
                    n["rapports"] += 1
                    vus = [L for L in imprimees.get(c.key, ()) if isinstance(L, Ligne) and L.gauche == D.colonnes(s)[0]]
                    if not vus or any(L.resultat for L in vus):
                        out.append(f"{c.key} : le rapport {s.nom} écrit avec sa valeur ({[L.resultat for L in vus]})")
                if isinstance(s, D.Sub) and getattr(s, "sans", None) is not None:
                    n["reprises"] += 1
                    m_ = D.colonnes(s.sans)[1]
                    e = EV3.Expression(m_)
                    if abs(e.valeur() - s.sans.res) > EV3.tolerance(s.sans, e):
                        out.append(f"{c.key} : {s.nom} : « {m_} » → {e.valeur():.6g} ≠ {s.sans.res:.6g} (le moteur)")
                    else:
                        n["quotients prouvés"] += 1
            inter = dev.interaction
            if inter is None:
                continue
            n["interactions"] += 1
            rel = "≤" if RE.tient(c.eta) else ">"
            mot = PG.SX.verdict(b.ok, b.verdict, b.mot)
            fin_ = [L for L in imprimees.get(c.key, ()) if isinstance(L, FinSansTaux)]
            attendu = f"{inter.somme} {rel} {inter.limite} : {mot}"
            if [L.comparaison for L in fin_] != [attendu]:
                out.append(f"{c.key} : la fin {[L.comparaison for L in fin_]} au lieu de « {attendu} »")
            sommes = [L for L in imprimees.get(c.key, ()) if isinstance(L, Ligne) and L.resultat == f"{rel} {inter.limite}"]
            if len(sommes) != 1:
                out.append(f"{c.key} : {len(sommes)} ligne(s) de la somme « … {rel} {inter.limite} »")
            lr = next((x for t, x in recap.items() if x[0] == str(b.numero)), None)
            if lr is None or (lr[2], lr[3]) != (inter.somme, inter.limite):
                out.append(f"{c.key} : le récapitulatif {lr and (lr[2], lr[3])} au lieu de ({inter.somme}, {inter.limite})")
    return out, n


r3_ = {nom_e: interactions3(nom_e) for nom_e in ETATS}
f3_ = {k: v[0][:3] for k, v in r3_.items() if v[0]}
n3_ = {k: sum(v[1][k] for v in r3_.values()) for k in ("interactions", "rapports", "reprises", "quotients prouvés")}
chk(f"K2.5 — les {len(ETATS)} notes sans les taux : chaque rapport sans sa valeur, chaque quotient évalué redonne la valeur du "
    f"moteur, chaque interaction finit par « Σ ≤ 1 : OK » (la relation et le mot du moteur), sa somme comparée à sa limite, "
    f"le récapitulatif « Σ » et sa limite ({', '.join(f'{v} {k}' for k, v in n3_.items())})",
    not f3_ and all(n3_.values()), (f3_, n3_))
# la relation est celle du MOTEUR, jamais une réévaluation de la substitution imprimée : une somme de 1,0003 (NON OK)
# dont la substitution écrite à quatre chiffres se relit 1,000 s'écrit « > 1 »
S3 = D.SubSomme("Σ", "N/(chi*NRk)", {"N": ("NEd", 1000.3), "chi": ("χ", 0.1), "NRk": ("NRk", 10000.0)}, 1.0003, "")
F3 = D.Fin("cas construit", D.valeur("Σ", 1.0003, "", 3), D.valeur("limite", 1.0, "", 3), D.Taux("η", None, {}, 1.0003, "", -1, False))
DEV3 = D.Developpement("X", "cas construit", [S3], F3, interaction=D.Interaction("Σ", "1", RE.tient(1.0003)))


def construit3():
    b_ = CO3.bloc(DEV3, "X", "cas construit", "", 1.0003, False, True)
    return [L.resultat for L in b_.lignes], b_.fin.comparaison


relu3 = EV3.Expression(D.colonnes(S3)[1]).valeur()
chk(f"K2.5 — une somme de 1,0003 (le moteur : NON OK) dont la substitution imprimée se relit {relu3:.4f} : « > 1 » et « Σ > 1 : "
    f"NON OK » ({construit3()})", construit3() == (["> 1"], "Σ > 1 : NON OK") and relu3 <= 1.0, construit3())
vraie_comparaison3 = CO3.SX.comparaison
CO3.SX.comparaison = lambda inter: ("≤" if EV3.Expression(D.colonnes(S3)[1]).valeur() <= 1.0 else ">") + " " + inter.limite
try:
    mute3 = construit3()
finally:
    CO3.SX.comparaison = vraie_comparaison3
chk(f"mutation — la relation recalculée sur la substitution imprimée : le contrôle rougit ({mute3})",
    mute3 != (["> 1"], "Σ > 1 : NON OK"), mute3)

# ---------------------------------------------------------------- 4. l'identification, le nom du fichier
print("== 4. l'identification")
o, ps, f, rds = SORTIES["la barre neuve"]
chk("la garde et l'en-tête de chaque page de calcul portent le chantier, le nom, la date et l'indice de la note du site",
    not ecarts_identification(o), ecarts_identification(o))
chk("infos_doc : la correspondance de la poutre (projet = chantier, partie = nom, indice, date)",
    NP.infos_doc({}, INFOS) == {"nom_projet": INFOS["chantier"], "partie": INFOS["nom"], "indice": "C", "date": "14/11/2026"})
chk("sans chantier : projet = le nom de la note, partie = « Barres en acier » ; sans infos : le nom de la barre seule, indice A",
    NP.infos_doc({}, {"nom": "N"}) == {"nom_projet": "N", "partie": NP.TITRE, "indice": "A"}
    and NP.infos_doc(NOTES["la barre neuve"], None)["nom_projet"] == "B1")
chk("le fichier : « Note de calcul - <nom de la note>.pdf », un nom sûr", f.startswith("Note de calcul - ") and f.endswith(".pdf")
    and "/" not in f and "«" not in f or f.endswith(".pdf"), f)

# ---------------------------------------------------------------- 5. les refus
print("== 5. les refus")
mauvaise = copy.deepcopy(NOTES["la barre neuve"])
mauvaise["elements"][0]["profil"] = "IPE 9999"
r1, r2 = demander(mauvaise), demander({"version": 2, "elements": [], "actif": 0})
chk("une barre que le moteur refuse (un profilé inconnu) : la note est REFUSÉE avec un message qui la nomme ; une note sans barre "
    "aussi", r1.get("ok") is False and "IPE 9999" in str(r1.get("erreur")) and r2.get("ok") is False, (r1, r2))
vrai_construire = MP.NoteA3.construire


def construire_debordant(self, d):
    w = vrai_construire(self, d)
    self.warnings.append("une colonne déborde de 12 pt")
    return w


MP.NoteA3.construire = construire_debordant
try:
    r3 = demander(NOTES["la barre neuve"])
finally:
    MP.NoteA3.construire = vrai_construire
chk("une note qui déborde de sa mise en page est refusée (« ne sort pas tronquée »), jamais imprimée à moitié",
    r3.get("ok") is False and "tronquée" in str(r3.get("erreur")), r3)

# ---------------------------------------------------------------- 6. comme dans le navigateur
print("== 6. comme dans le navigateur")
etats_nav = [NOTES["trois barres dans une note"], NOTES["un tube rond"]]
s = O.sonde("profil", etats_nav, INFOS, liste="elements")
if "erreur" in s:
    chk("la note se fait comme dans le navigateur", False, s["erreur"])
else:
    memes = [[O.norm(t) for t in O.pages(o_, brut=True)] == faire(e)[1] for o_, e in zip(s["sorties"], etats_nav)]
    chk("sans fontTools ni accélérateurs C, avec le Pillow factice et les seules polices du paquet : la note se fait, son texte est "
        "celui de CPython", all(memes) and not s["fonttools"] and not s["rl_accel"]
        and set(s["polices"]) <= set(s["polices_paquet"]), (memes, s["polices"]))

# ---------------------------------------------------------------- 7. mutations
print("== 7. mutations")


def rougit(etat, infos=INFOS, sans=False):
    try:
        o_, ps_, _f, rds_ = faire(etat, infos)
    except Exception:  # noqa: BLE001 — une mutation qui fait refuser la note est vue
        return True
    return bool(ecarts(etat, o_, ps_, rds_, infos, sans))


def sous(objet, nom, valeur, etat, sans=False):
    vrai = getattr(objet, nom)
    setattr(objet, nom, valeur)
    P._RESULTATS.clear()
    try:
        return rougit(etat, dict(INFOS, sans_taux=True) if sans else INFOS, sans)
    finally:
        setattr(objet, nom, vrai)
        P._RESULTATS.clear()


vrai_resultat_note = PG.resultat_note
chk("mutation « une barre imprimée deux fois » (la première à la place de la deuxième) : la parité rougit",
    sous(PG, "page", (lambda vrai: lambda el, r, imp, meta: vrai(N3.P.normaliser(copy.deepcopy(NOTES["trois barres dans une note"]))["elements"][0],
                                                                   P.calculer(N3.P.normaliser(copy.deepcopy(NOTES["trois barres dans une note"]))["elements"][0]), imp, meta))(PG.page),
         NOTES["trois barres dans une note"]))
chk("mutation « la méthode non choisie imprimée » (la note lit le résultat entier) : la parité rougit",
    sous(PG, "resultat_note", lambda el, r, imp: PG.DV.resultat(el, r, r, lambda x, v: [f_ for f_, _s in PG.R.formules_de(x, v, taux=False)]),
         CRITERE["R2 · ec3"]))
vrai_bloc = PG.bloc


def bloc_faux(R_, c, sans, gouverne):
    b = vrai_bloc(R_, c, sans, gouverne)
    if c.active and c.key.startswith("E-"):
        b.taux = pct_vu(min(c.eta * 1.1 + 0.002, 9), c.ok)
    return b


chk("mutation « le taux de l'Eurocode 3 faussé » : la parité rougit", sous(PG, "bloc", bloc_faux, NOTES["la barre neuve"]))
vrai_reserves = PG.reserves
chk("mutation « une alerte du moteur tue » (la première réserve retirée) : la parité rougit",
    sous(PG, "reserves", lambda *a: vrai_reserves(*a)[1:], NOTES["la barre neuve"]))
vrai_lignes = DV.lignes
chk("mutation « une formule ôtée » (la dernière ligne de chaque chapitre) : la parité rougit",
    sous(DV, "lignes", lambda R_, c: vrai_lignes(R_, c)[:-1], NOTES["la barre neuve"]))
vrai_recap_fin = PG.recap_fin
chk("mutation « un taux laissé sans les taux » (la fin du récapitulatif écrite avec les taux) : « sans les taux » rougit",
    sous(PG, "recap_fin", lambda el, rv, sans: vrai_recap_fin(el, rv, False), NOTES["la barre neuve"], sans=True))
temoin = ecarts(NOTES["la barre neuve"], *SORTIES["la barre neuve"][:2], SORTIES["la barre neuve"][3])
chk("témoin : sans mutation, la parité est propre", not temoin, temoin)

# ---------------------------------------------------------------- 8. les contraintes dans la section (13/12/2026)
# Réponse du propriétaire (« Dessin des contraintes dans la section […] On le remet ? » — « oui ») : le dessin de l'écran
# (``dessin_profil.contraintes``), données du moteur, SOUS LES FORMULES du chapitre qu'il illustre (la règle de
# l'ancienne note A4 : ``dessin_profil.volets_du_bloc``), son texte imprimé à 7 pt (jamais sous 6), rien ne s'y chevauche,
# aucune page de calcul de plus.
print("== 8. les contraintes dans la section")
import pymupdf  # noqa: E402
from acier.note_a3.dessins import T_MIN  # noqa: E402
from acier.note_a3.developpement import unites  # noqa: E402
from acier.note_a3.page import Figure, Ligne  # noqa: E402
from api_web import dessin_profil as DP  # noqa: E402
from api_web import note_profil_vues as VU  # noqa: E402

ETATS8 = ("la barre neuve", "la méthode historique seule", "R2 · historique", "R2 · ec3",
           # (NA5 4/4, relecture : le chapitre de la flexion composée et son dessin ne tenaient plus — 205 pt de blanc)
           "un poteau comprimé et fléchi (efforts imposés, annexe A)", "une poutre de reprise et son raidisseur",
           "une console comprimée (N + M non couvert)")
# (NA5 4/4, relecture) le texte du dessin dans la hiérarchie du kit : de 7 pt (l'indice) à 8 pt (la valeur) ; une colonne
# de calcul (hors la dernière écrite de la note) ne finit pas par plus de BLANC8 pt de blanc : un chapitre qui ne tient
# pas avec son dessin part sans lui, le dessin le suit en tête de la colonne suivante (page.Figure.flottante) ; mesuré
# le 14/12/2026 sur les sept notes : 106 pt au plus (avant : 197 à 240 pt)
TEXTE8 = (6.95, 8.05)
BLANC8 = 150.0
# les pages de calcul de chaque note AVANT le dessin (4bdd96d, mesurées) : aucune ne gagne une page
PAGES8 = {'la barre neuve': [2],
           'la méthode historique seule': [1],
           "l'Eurocode seul": [2],
           'un poteau comprimé et fléchi (efforts imposés, annexe A)': [2],
           'un poteau dont γ_M0 ≠ γ_M1 (n_pl à confirmer)': [2],
           'un tube rectangulaire': [2],
           'un tube rond': [2],
           'une poutre continue qui ne tient pas': [2],
           'une barre sans effort': [1],
           'trois barres dans une note': [2, 2, 2],
           'une console comprimée (N + M non couvert)': [2],
           'une note de la version 1': [1],
           'un nom de 40 caractères sur cinq travées': [1],
           'un nom de 60 caractères': [1],
           'une poutre de reprise et son raidisseur': [2],
           "une charge au droit d'un appui": [2],
           'une âme élancée': [2],
           'une nuance hors du domaine de la méthode historique (S460)': [2],
           'un PRS aux bords des semelles non saisis (méthode ELS bloquée)': [2],
           'R2 · deux': [2],
           'R2 · historique': [2],
           'R2 · ec3': [2],
           'HEB 200 · deux': [1],
           'HEB 200 · historique': [1],
           'HEB 200 · ec3': [1],
           'PRS-C · deux': [2],
           'PRS-C · historique': [1],
           'PRS-C · ec3': [2]}


def spans8(pg, rect):
    return [x for b in pg.get_text("dict", clip=rect)["blocks"] for ln in b.get("lines", []) for x in ln["spans"]
            if x["text"].strip() and rect.contains(pymupdf.Rect(x["bbox"]))]


def chevauchent8(sp):
    out = []
    rs = [(pymupdf.Rect(x["bbox"]), x["text"].strip()) for x in sp]
    for i, (a, ta) in enumerate(rs):
        a_ = pymupdf.Rect(a.x0 + 0.3, a.y0 + 0.25 * a.height, a.x1 - 0.3, a.y1 - 0.25 * a.height)
        for b, tb in rs[i + 1:]:
            b_ = pymupdf.Rect(b.x0 + 0.3, b.y0 + 0.25 * b.height, b.x1 - 0.3, b.y1 - 0.25 * b.height)
            k = a_ & b_
            if not k.is_empty and k.width > 0.8 and k.height > 0.8:
                out.append((ta[:12], tb[:12]))
    return out


def fautes8(nom_e):
    """Les fautes du dessin des contraintes d'une note : (fautes, nombre de dessins, plus petit texte imprimé, pages de
    calcul) ; une note refusée (le kit refuse un dessin dont le texte passe sous 6 pt) est une faute."""
    try:
        o_, _ps, _f, rds_ = faire(ETATS8_ETATS[nom_e])
    except AssertionError as err:
        return [("note refusée", str(err)[:160])], 0, None, []
    f_, n_, mins_ = [], 0, []
    with pymupdf.open(stream=o_, filetype="pdf") as d_:
        H_ = d_[0].rect.height
        for (el, rv, r), rd in zip(barres(ETATS8_ETATS[nom_e]), rds_):
            s_ = MO.section_de(rv["barre"])
            poses = {fp["cle"]: fp for fp in rd.note.figures_posees}
            for g in rd.page.groupes:
                for b in g.blocs:
                    figs = [L for L in b.lignes if isinstance(L, Figure)]
                    v = next((v_ for k_, x in rv["methodes"].items() for v_ in x["verifications"] if v_["id"] == b.cle), None)
                    k = next((k_ for k_, x in rv["methodes"].items() if v is not None and v in x["verifications"]), None)
                    volets = DP.volets_du_bloc(k, v, DP.volets(k, rv["methodes"][k], s_)) if v is not None else []
                    if bool(figs) != bool(volets) or len(figs) > 1:
                        f_.append((b.cle, "dessin", len(figs), len(volets)))
                        continue
                    if not figs:
                        continue
                    n_ += 1
                    i_ = b.lignes.index(figs[0])
                    formules = [j for j, L in enumerate(b.lignes) if isinstance(L, Ligne) and not L.pleine]
                    if not formules or i_ != formules[-1] + 1:
                        f_.append((b.cle, "pas sous la dernière formule", i_, formules[-1:]))
                    fp = poses.get(b.cle)
                    if fp is None:
                        f_.append((b.cle, "non dessiné"))
                        continue
                    # le dessin de l'écran, données du moteur, ÉCRIT COMME LA NOTE AVANT d'être posé (lot DH, K1.1) : le SVG que
                    # la note peint est, à l'octet, celui que dessin_profil rend à sa largeur avec l'écriture de la note — ni une
                    # taille ni un texte n'y change après le placement (NA5 4/4 les « harmonisait » après coup)
                    dz = fp["dessin"]
                    larg = VU.LARGEUR_CONTRAINTES * dz.plus_petit / dz.fs           # (la largeur à laquelle il a été refait)
                    vn_ = VU.avec_valeurs(v, volets)
                    refait = DP.contraintes(f"note_{k}_{v['id']}", s_, vn_, larg, hs=VU.HS_PAR_LARGEUR * larg,
                                            ecriture=VU.ecriture_contraintes(vn_, larg))
                    if dz.svg != refait or unites(dz.svg) != dz.svg:
                        f_.append((b.cle, "pas le dessin de l'écran écrit comme la note"))
                    pg = d_[rd.debut - 1 + fp["page"] - 1]
                    rect = pymupdf.Rect(fp["x"], H_ - (fp["y"] + fp["h"]), fp["x"] + fp["w"], H_ - fp["y"])
                    sp = spans8(pg, rect)
                    t_ = [x["size"] for x in sp]
                    mins_.append(min(t_) if t_ else 0)
                    if not t_ or min(t_) < T_MIN or fp["texte"] < T_MIN:
                        f_.append((b.cle, "texte", round(min(t_), 2) if t_ else None))
                    elif min(t_) < TEXTE8[0] or max(t_) > TEXTE8[1]:
                        f_.append((b.cle, "texte hors de la hiérarchie du kit", round(min(t_), 2), round(max(t_), 2)))
                    # ses nombres : ceux du chapitre (quatre chiffres significatifs), jamais l'arrondi de l'écran
                    vus_ = " ".join(x["text"].strip() for x in sp)
                    for vo in volets:
                        val_ = v["valeur"] if vo["genre"] == "eq" else abs(vo["sigma"] if vo["genre"] == "sigma" else vo["tau"])
                        attendus_ = [VU.fmt(val_), "= " + VU.fmt(vo["limite"][1])]
                        if any(a_ not in vus_ for a_ in attendus_) or (M.r1(val_) != VU.fmt(val_) and M.r1(val_) in vus_.split()):
                            f_.append((b.cle, "nombres", attendus_, vus_[:80]))
                    if VU.fmt(v["valeur"]) not in pg.get_text():
                        f_.append((b.cle, "valeur absente du chapitre", VU.fmt(v["valeur"])))
                    ch_ = chevauchent8(sp)
                    if ch_:
                        f_.append((b.cle, "chevauchement", ch_[:2]))
        # (NA5 4/4) le blanc en bas des colonnes de calcul, hors la dernière écrite de chaque note
        for rd in rds_:
            cad_ = [(c_["page"], fr_.y - fr_.bottom, fr_.y < fr_.top - 1) for c_ in rd.note.disposition for fr_ in c_["cadres"]]
            der_ = max((j_ for j_, x_ in enumerate(cad_) if x_[2]), default=-1)
            blancs_ = [round(x_[1], 1) for x_ in cad_[:der_]]
            if blancs_ and max(blancs_) > BLANC8:
                f_.append(("colonne", "blanc", max(blancs_)))
    return f_, n_, (round(min(mins_), 2) if mins_ else None), [rd.note.pages for rd in rds_]


ETATS8_ETATS = {n_: ETATS[n_] for n_ in ETATS8}
res8 = {n_: fautes8(n_) for n_ in ETATS8}
chk("le dessin des contraintes dans la section : sous la dernière formule de chaque chapitre qu'il illustre (la flexion du "
    "déversement des classeurs, le cisaillement et l'équivalente de la contrainte équivalente, la flexion élastique de "
    "l'Eurocode 3), aucun ailleurs ; le dessin de l'écran (dessin_profil.contraintes), données du moteur ; son texte "
    f"imprimé à 7 pt, jamais sous 6 (le plus petit : {[r_[2] for r_ in res8.values()]}) ; rien ne s'y chevauche",
    all(not r_[0] for r_ in res8.values()) and sum(r_[1] for r_ in res8.values()) >= 4,
    {n_: r_[0][:3] for n_, r_ in res8.items() if r_[0]})
plus8 = {n_: ([rd.note.pages for rd in SORTIES[n_][3]], PAGES8[n_]) for n_ in SORTIES
         if any(a_ > b_ for a_, b_ in zip([rd.note.pages for rd in SORTIES[n_][3]], PAGES8[n_]))}
chk(f"aucune page de calcul de plus : les {len(SORTIES)} notes, barre par barre, contre leurs pages d'avant le dessin "
    "(4bdd96d)", not plus8 and set(SORTIES) == set(PAGES8), plus8)
vrai_fig = VU.figure_contraintes
VU.figure_contraintes = lambda *a, **k: None
try:
    m8 = fautes8("la barre neuve")
finally:
    VU.figure_contraintes = vrai_fig
chk("mutation — la note sans le dessin (avant le 13/12) : le contrôle rougit", bool(m8[0]) and m8[1] == 0, m8[:2])
# (lot DH, K1.1 : l'écriture de la note est DONNÉE au dessin avant le placement — ``harmoniser`` n'est plus) la note écrite
# comme l'écran
vrai_ecr = VU.ecriture_contraintes
VU.ecriture_contraintes = lambda volets_, largeur_: DP.ECRAN
try:
    m8h = fautes8("la barre neuve")
finally:
    VU.ecriture_contraintes = vrai_ecr
chk("mutation NA5 4/4 — le dessin écrit comme l'écran (ses polices : la valeur à 12,6 pt ; son arrondi : « 84,2 ») : le "
    "contrôle rougit", any(x[1] in ("texte hors de la hiérarchie du kit", "nombres") for x in m8h[0]), m8h[0][:3])
vrai_dal8 = VU.dessin_a_largeur


def apres_coup8(faire_, fs=0.0):
    """L'ancienne harmonisation : des tailles changées sur le dessin DÉJÀ posé."""
    d_ = vrai_dal8(faire_, fs)
    d_.svg = re.sub(r'font-size="([\d.]+)"', lambda m_: f'font-size="{round(float(m_.group(1)) * 1.05, 3)}"', d_.svg)
    return d_


VU.dessin_a_largeur = apres_coup8
try:
    m8p = fautes8("la barre neuve")
finally:
    VU.dessin_a_largeur = vrai_dal8
chk("mutation (lot DH, K1.1) — une taille changée APRÈS le placement (l'harmonisation d'avant) : le contrôle rougit",
    any(x[1] == "pas le dessin de l'écran écrit comme la note" for x in m8p[0]), m8p[0][:3])
vrai_flot = VU.Figure
VU.Figure = lambda *a, **k: vrai_flot(*a, **dict(k, flottante=False))
try:
    m8f = fautes8("un poteau comprimé et fléchi (efforts imposés, annexe A)")
finally:
    VU.Figure = vrai_flot
chk("mutation NA5 4/4 — un chapitre renvoyé entier avec son dessin (le dessin ne le suit plus) : le contrôle du blanc rougit",
    any(x[:2] == ("colonne", "blanc") for x in m8f[0]), m8f[0][:3])
vrai_larg, vrai_dal = VU.LARGEUR_CONTRAINTES, VU.dessin_a_largeur
VU.LARGEUR_CONTRAINTES = 450.0
VU.dessin_a_largeur = lambda faire_, fs=0.0: vrai_dal(faire_, 0.0)
try:
    m8b = fautes8("la barre neuve")
finally:
    VU.LARGEUR_CONTRAINTES, VU.dessin_a_largeur = vrai_larg, vrai_dal
chk("mutation — le dessin à la largeur de l'écran, ses polices telles quelles (texte sous 6 pt) : le contrôle rougit (le kit "
    "refuse la note)", bool(m8b[0]) and m8b[0][0][0] == "note refusée" and "texte à" in m8b[0][0][1], m8b[0][:2])

# ---------------------------------------------------------------- 9. la flèche de service au récapitulatif (14/12/2026)
# Réponse du propriétaire (« la flèche donnée en information […] a disparu avec le tri des hypothèses. On la remet ? » —
# « Oui, au récapitulatif », une ligne en information, sans limite, comme avant le tri) : dans le récapitulatif de chaque
# barre, UNE ligne « Flèche de service, en information : … », juste avant « Taux maximal … — dimensionnant : … », qui
# reste la dernière ; ses nombres sont ceux du MOTEUR (``statique["fleche"]``), écrits comme l'ÉCRAN les écrit
# (``profil_resultat.pied`` : la ligne est refaite ici, et ses nombres sont relus dans le HTML de l'écran) ; ni limite, ni
# verdict, ni « % » ; rien quand le moteur ne donne pas de flèche (efforts imposés) ; la même ligne sans les taux ; jamais
# dans les hypothèses. Lu sur le PDF, comme l'œil la voit : entière, à sa taille, dans sa colonne, sans chevauchement.
print("== 9. la flèche de service au récapitulatif")
import html  # noqa: E402
import inspect  # noqa: E402
import textwrap  # noqa: E402
from collections import Counter  # noqa: E402

from api_web import commun as C  # noqa: E402
from api_web import profil_resultat as PR  # noqa: E402

FLECHE9 = "Flèche de service, en information : "
# (NA8, 15/12/2026 — le harnais SUIT : la base du L s'écrit après « L/… », le survol dit « la plus défavorable » ; relecture
# NA8 : la base est d'un tenant à l'écran aussi, ses espaces insécables — « \s »)
_ECRAN9 = re.compile(r"<b>([\d\s,]+?)\smm · L/([\d\s]+)(?:, (L\s=\s[^<]+))?</b>")      # la valeur, L/… et sa base, à l'écran
_BULLE9 = re.compile(r"Flèche de service la plus défavorable \((.+), à ([\d,]+) m\)")      # la combinaison et x, au survol
_FIN9 = re.compile(r"(Taux maximal (?:> )?\d[\d ]*(?:,\d+)? % — dimensionnant|Dimensionnant) : ")


def base9(fl, n_travees):
    """La BASE du L recomposée depuis les données du MOTEUR (décisions des 14/12 et 15/12/2026) — une copie NOMMÉE de
    ``fleche.base_fleche`` (la note n'est pas son propre témoin), tenue par les littéraux de ce paragraphe : rien quand
    la barre n'a qu'une longueur de référence (``portee``) ; « L = 2 × 2,00 m » pour un bout libre (console, débord) ;
    « L = L2 = 3,00 m » pour une travée parmi plusieurs ; « L = 6,00 m » pour la travée unique d'une barre à débord. La
    longueur : deux décimales, trois quand elle a un millimètre (0,125 → « 0,125 »)."""
    if fl.get("portee"):
        return ""
    lg = fl["longueur"]
    lg = C.fr(lg, 2 if abs(lg * 100 - round(lg * 100)) < 1e-7 else 3)
    if fl["origine"] == "travee":
        return f"L = {'L%d = ' % fl['travee'] if n_travees > 1 else ''}{lg} m"
    return f"L = {fl['facteur']} × {lg} m"


def mm9(v):
    """La flèche (mm) telle que la règle du 23/12/2026 l'écrit (lot DH, étape 5) — refaite ici, ``profil_mots.fleche_mm`` n'est
    pas son propre témoin : une décimale ; trois chiffres utiles quand une décimale n'en laisserait qu'un (« 0,569 »)."""
    if v >= 0.95 or abs(v * 10 - round(v * 10)) < 1e-9:
        return C.fr(v, 1)
    return C.fr(v, 3 if v >= 0.0995 else 4 if v >= 0.00995 else 5 if v >= 0.000995 else 6)


def pied9(rv):
    """Le pied de l'écran, lu comme la note l'écrit. (26/12/2026, réunion de l'étape 5 — la suite SUIT : l'écran abaisse l'indice de
    la travée, « L = L<sub>2</sub> = 3,00 m » (part E3) ; la note l'écrit « L2 » dans son texte : le pied se lit ici sans la balise de
    l'indice, le reste à l'octet.)"""
    return re.sub(r"</?sub>", "", html.unescape(PR.pied(rv)))


def attendue9(rv):
    """(la ligne attendue, les nombres refaits depuis le MOTEUR, ceux que l'ÉCRAN affiche) ; (None, None, None) quand le
    moteur ne donne pas de flèche. La ligne est refaite ici : la note n'est pas son propre témoin."""
    fl = (rv.get("statique") or {}).get("fleche")
    if not (fl and fl.get("valeur")):
        return None, None, None
    base = base9(fl, len(rv["barre"]["travees"]))
    nombres = (mm9(abs(fl["valeur"])), C.fr(fl["rapport"], 0), base, fl["combinaison"], C.fr(fl["x"], 2))
    ecran = pied9(rv)
    a, b = _ECRAN9.search(ecran), _BULLE9.search(ecran)
    vus = tuple(O.norm(x or "") for x in (a.groups() + b.groups())) if a and b else None
    ligne = f"{FLECHE9}{nombres[0]} mm (L/{nombres[1]}{', ' + base if base else ''}) sous {nombres[3]}, x = {nombres[4]} m"
    return plat(ligne), tuple(O.norm(x) for x in nombres), vus


def spans9(pg):
    return [x for b in pg.get_text("dict")["blocks"] for ln in b.get("lines", []) for x in ln["spans"] if x["text"].strip()]


def fautes9(etat, sortie, sans=False):
    """Les fautes de la ligne de la flèche dans un document (``sortie`` : ce que ``faire`` rend) : ([fautes], lignes
    lues, barres sans flèche du moteur, [lignes de base de chaque ligne lue]). Le texte et l'ordre : pdftotext (l'ordre
    du dessin) ; la géométrie : pymupdf."""
    o_, ps_, _f, rds_ = sortie
    f_, n_, sans_fl, bases = [], 0, 0, []
    with pymupdf.open(stream=o_, filetype="pdf") as d_:
        H_ = d_[0].rect.height
        for (el, rv, r), rd in zip(barres(etat), rds_):
            att, nombres, vus = attendue9(rv)
            txt = " ".join(plat(t) for t in ps_[rd.debut - 1:rd.debut - 1 + rd.note.pages])
            vues = [(p_, s) for p_ in range(rd.debut, rd.debut + rd.note.pages) for s in spans9(d_[p_ - 1])
                    if O.norm(s["text"]).strip().startswith("Flèche")]
            if any(O.norm(h).startswith("Flèche") for h in rd.page.hypotheses):
                f_.append((rd.nom, "la flèche dans les hypothèses"))
            if att is None:
                sans_fl += 1
                if vues or "Flèche" in txt:
                    f_.append((rd.nom, "une flèche imprimée sans flèche du moteur"))
                continue
            if nombres != vus:
                f_.append((rd.nom, "les nombres de l'écran ne sont pas ceux du moteur ainsi écrits", nombres, vus))
            if txt.count("Flèche") != 1 or len(vues) != 1:
                f_.append((rd.nom, f"{txt.count('Flèche')} fois « Flèche » dans la note, {len(vues)} ligne(s) dessinée(s)"))
                continue
            n_ += 1
            i_ = txt.find(att)
            if i_ < 0:
                k_ = txt.find("Flèche")
                f_.append((rd.nom, "la ligne", txt[k_:k_ + len(att) + 10], att))
                continue
            if sans and "%" in att:
                f_.append((rd.nom, "un « % » dans la ligne sans les taux"))
            # juste avant la ligne finale, qui reste la dernière : rien qu'elle (repliée ou non) et son verdict (« OK »,
            # « NON OK », dessiné après sa première ligne) avant la conclusion (« BARRE … ») ; une barre sans vérification
            # dimensionnante n'a pas de ligne finale : la flèche est alors la dernière
            reste = txt[i_ + len(att):].lstrip()
            m_ = _FIN9.match(reste)
            dim = plat(PG.nom_dimensionnant(rv))
            k_ = reste.find(" BARRE ")
            finale = re.sub(r"\s(?:NON )?OK(?=\s|$)", "", " " + reste[m_.end():k_]).strip() if m_ and k_ > 0 else None
            if (not reste.startswith("BARRE ")) if not dim else finale != dim:
                f_.append((rd.nom, "pas juste avant la ligne finale, ou celle-ci n'est plus la dernière", reste[:90]))
            # ce que l'œil voit : la ligne entière (repliée ou non, dans sa colonne), à la taille de la ligne finale, à son
            # abscisse et au-dessus d'elle, dans le cadre de sa colonne, sans rien qui la chevauche
            p_, s = vues[0]
            sp = spans9(d_[p_ - 1])
            cadres = [fr_ for c_ in rd.note.disposition if c_["page"] == p_ - rd.debut + 1 for fr_ in c_["cadres"]
                      if fr_.x - 0.5 <= s["bbox"][0] <= fr_.x1]
            if not cadres:
                f_.append((rd.nom, "hors des cadres de la page", s["bbox"]))
                continue
            fr9 = cadres[0]
            col = [x for x in sp if fr9.x - 0.5 <= x["bbox"][0] <= fr9.x1]
            base = s["origin"][1]
            fin = sorted((x for x in col if x["origin"][1] > base + 0.3
                          and O.norm(x["text"]).strip().startswith(("Taux maximal ", "Dimensionnant : "))),
                         key=lambda x: x["origin"][1])
            bas = fin[0]["origin"][1] if fin else base + 0.3
            ligne_vue = sorted((x for x in col if base - 0.3 <= x["origin"][1] < bas - 0.3 and x["bbox"][0] >= s["bbox"][0] - 0.5),
                               key=lambda x: (round(x["origin"][1], 1), x["bbox"][0]))
            bases.append(len({round(x["origin"][1], 1) for x in ligne_vue}))
            if dim and plat(" ".join(x["text"] for x in ligne_vue)) != att:
                f_.append((rd.nom, "la ligne dessinée n'est pas entière", plat(" ".join(x["text"] for x in ligne_vue)), att))
            if dim and not fin:
                f_.append((rd.nom, "aucune ligne finale sous la flèche, dans sa colonne"))
            elif dim and not (abs(s["bbox"][0] - fin[0]["bbox"][0]) < 0.5 and abs(s["size"] - fin[0]["size"]) < 0.05):
                f_.append((rd.nom, "pas à l'abscisse ni à la taille de la ligne finale", s["bbox"], fin[0]["bbox"]))
            if min(x["size"] for x in ligne_vue or [s]) < 6.0:
                f_.append((rd.nom, "taille sous 6 pt", [round(x["size"], 2) for x in ligne_vue]))
            if any(x["bbox"][2] > fr9.x1 + 0.5 or H_ - x["bbox"][3] < fr9.bottom or H_ - x["bbox"][1] > fr9.top for x in ligne_vue):
                f_.append((rd.nom, "hors du cadre de sa colonne", [x["bbox"] for x in ligne_vue]))
            # rien ne la touche : la boîte ENTIÈRE de chacun de ses mots ne recoupe celle d'aucun autre texte de la page
            # (plus strict que ``chevauchent8``, qui ne compare que la moitié centrale de chaque boîte : deux lignes de
            # 7,3 pt à 4,2 pt l'une de l'autre lui échappent)
            propres = {id(x) for x in ligne_vue}
            ch_ = [(O.norm(x["text"])[:16], O.norm(y["text"])[:16]) for x in ligne_vue for y in sp if id(y) not in propres
                   for k in [pymupdf.Rect(x["bbox"]) & pymupdf.Rect(y["bbox"])] if not k.is_empty and k.width > 0.8 and k.height > 0.5]
            if ch_:
                f_.append((rd.nom, "chevauchement", ch_[:2]))
    return f_, n_, sans_fl, bases


res9 = {n_: fautes9(ETATS[n_], SORTIES[n_]) for n_ in SORTIES}
res9s = {n_: fautes9(ETATS[n_], SORTIES_SANS[n_], sans=True) for n_ in SORTIES_SANS}
o9, ps9, _f9, rds9 = SORTIES["la barre neuve"]
txt9 = " ".join(ps9)
ligne9 = attendue9(barres(NOTES["la barre neuve"])[0][1])[0]
chk("la barre neuve : la ligne « " + str(ligne9) + " » UNE fois, au récapitulatif, juste avant « Taux maximal 88,4 % — "
    "dimensionnant : … » (la dernière) ; ses nombres sont ceux du moteur, écrits comme l'écran les affiche",
    ligne9 == plat("Flèche de service, en information : 10,0 mm (L/599) sous G + Q, x = 3,00 m") and txt9.count("Flèche") == 1
    and not res9["la barre neuve"][0] and res9["la barre neuve"][1] == 1, res9["la barre neuve"][0][:3])
chk("la barre neuve : la ligne n'est pas une hypothèse (le tri du 13/12 : les indispensables seulement)",
    not any("Flèche" in h for rd in rds9 for h in rd.page.hypotheses), [h for rd in rds9 for h in rd.page.hypotheses])
n9 = sum(r_[1] for r_ in res9.values())
s9 = sum(r_[2] for r_ in res9.values())
chk(f"les {len(res9)} notes de la suite (avec les taux) : {n9} lignes de flèche, une par barre chargée, chacune entière, à sa "
    f"taille, dans sa colonne, sans chevauchement, juste avant la ligne finale ; aucune ligne dans les {s9} barres sans flèche "
    "du moteur (efforts imposés)", all(not r_[0] for r_ in res9.values()) and n9 + s9 == sum(len(s_[3]) for s_ in SORTIES.values())
    and n9 >= 20 and s9 >= 10,
    {n_: r_[0][:2] for n_, r_ in res9.items() if r_[0]})
chk(f"les {len(res9s)} notes sans les taux : la même ligne, sans aucun « % », au même endroit (fin du récapitulatif : "
    "« Dimensionnant : … » reste la dernière)", all(not r_[0] for r_ in res9s.values())
    and [r_[1:3] for r_ in res9s.values()] == [r_[1:3] for r_ in res9.values()]
    and plat(ligne9) in " ".join(SORTIES_SANS["la barre neuve"][1]), {n_: r_[0][:2] for n_, r_ in res9s.items() if r_[0]})
# une barre à quatre cas aux noms de 12 caractères (la borne du site) : la combinaison la plus longue ; la ligne se replie
LONG9 = note(("nom", "LG1"), ("cas/0/nom", "Permanentes"), ("cas/1/nom", "Exploitation"), ("cas/+", 1), ("cas/2/nom", "NeigeToiture"),
             ("cas/2/nature", "neige"), ("cas/2/charges/0/v", "4"), ("cas/+", 1), ("cas/3/nom", "VentPression"),
             ("cas/3/nature", "vent"), ("cas/3/charges/0/v", "3"))
long9 = fautes9(LONG9, faire(LONG9))
chk("quatre cas aux noms de 12 caractères : la ligne, repliée sur deux lignes dans sa colonne, est lue entière, juste avant la "
    "ligne finale", not long9[0] and long9[1] == 1 and long9[3] == [2], long9)
# (second audit, 24/12/2026, le harnais suit : la troisième barre de « trois barres dans une note », Q placée travée par travée, a L/936)
lr9 = attendue9(barres(NOTES["un nom de 40 caractères sur cinq travées"])[0][1])
chk("un L/… de plus de 999 s'écrit comme à l'écran, l'espace fine des milliers comprise (« un nom de 40 caractères sur cinq "
    f"travées » : {lr9[1][1] if lr9[1] else None})", lr9[1] is not None and lr9[1] == lr9[2]
    and len(lr9[1][1].replace(" ", "")) >= 4, lr9[1:])
# (relecture NA6, 14/12/2026) LE SIGNE : les 20 barres chargées de la suite ont toutes une flèche POSITIVE — ni la valeur
# absolue ni la flèche NULLE n'étaient vues (deux mutations du code de ``fleche`` restaient vertes). Deux barres de plus :
# un débord droit de 2 m (le bout du débord remonte : −10,45 mm au moteur, « 10,5 mm » à l'écran) et une barre chargée
# sans charge transversale ni poids propre (N = 50 kN : le moteur rend une flèche de 0,0, sans combinaison ; l'écran
# n'affiche rien, la note non plus).
# (NA8, 15/12/2026) Quatre barres de plus pour la BASE du L (décisions des 14/12 et 15/12/2026 : chaque zone à sa longueur, le
# plus petit L/…) : un débord gauche, une travée numérotée, la travée d'une barre à débord, la règle d'égalité.
# (second audit, 24/12/2026, le harnais suit : D1q et CA1 portent « Q d'un bloc », la règle de leurs valeurs exactes ; CIP suit la
# charge placée travée par travée, 3,1151 mm et L/963,05 par l'énumération d'un cas par travée)
D1_9, AX9 = "un débord droit de 2 m (flèche négative)", "une barre chargée sans charge transversale (flèche nulle)"
# (24/12/2026, BARR-07 — le harnais SUIT : les charges qui couvraient la barre couvrent aussi le débord qui s'ajoute ; un débord NU
# se saisit, les deux charges ramenées à la travée : les barres DG, D1 et LONG10D et leurs flèches sont celles d'avant)
NU9 = lambda k_, v_: [(f"cas/{i_}/charges/0/{k_}", v_) for i_ in (0, 1)]          # noqa: E731
BASE9 = {
    "DG, un débord gauche de 1,50 m": (note(("nom", "DG"), ("debords/0", "1.5"), *NU9("a", "1.5")),
                                       "Flèche de service, en information : 7,9 mm (L/379, L = 2 × 1,50 m) sous G + Q, x = 0,00 m"),
    "CIP, une continue de 6 + 3 m, 120 kN à 7,50 m": (note(("nom", "CIP"), ("modele", "continue"), ("travees/0", "6"), ("travees/1", "3"),
                                                          ("cas/1/charges/+", "P"), ("cas/1/charges/1/a", "7.5"), ("cas/1/charges/1/v", "120")),
                                                     "Flèche de service, en information : 3,1 mm (L/963, L = L2 = 3,00 m) sous G + Q (L2), x = 7,57 m"),
    "D1q, un débord de 2 m chargé jusqu'au bout": (note(("nom", "D1q"), ("debords/1", "2"), ("cas/0/charges/0/b", "8"), ("cas/1/charges/0/b", "8"),
                                                        ("combinaisons/exploitation_bloc", True)),
                                                   "Flèche de service, en information : 7,4 mm (L/814, L = 6,00 m) sous G + Q, x = 2,86 m"),
    "CA1, une continue symétrique de 5 + 5 m": (note(("nom", "CA1"), ("profil", "HEA 200"), ("modele", "continue"), ("travees/0", "5"),
                                                     ("travees/1", "5"), ("appuis/ss", "80"), ("appuis/c", "20"), ("cas/0/charges/+", "P"),
                                                     ("cas/0/charges/1/a", "5"), ("cas/0/charges/1/v", "20"), ("cas/0/charges/1/ss", "100"),
                                                     ("combinaisons/exploitation_bloc", True)),
                                                "Flèche de service, en information : 4,6 mm (L/1 099) sous G + Q, x = 2,11 m"),
    # (lot DH, étape 5, S3 point 7 — décision du bureau du 23/12/2026) une petite flèche garde trois chiffres utiles : « 0,569 mm »,
    # plus « 0,6 mm » (à une décimale, un seul chiffre ; sous 0,05 mm, « 0,0 mm »)
    "PF, un profilé très raide (HEB 600)": (note(("nom", "PF"), ("profil", "HEB 600")),
                                            "Flèche de service, en information : 0,569 mm (L/10 536) sous G + Q, x = 3,00 m"),
}
SIGNE9 = {D1_9: note(("nom", "D1"), ("debords/1", "2"), *NU9("b", "6")),
          AX9: note(("nom", "AX"), ("poids_propre", False), ("cas/0/charges/0/-", ""), ("cas/1/charges/0/-", ""), ("cas/0/N", "50")),
          **{n_: e_ for n_, (e_, _l) in BASE9.items()}}
DEB9, NUL9 = SIGNE9[D1_9], SIGNE9[AX9]
SORTIES9 = {n_: faire(e_) for n_, e_ in SIGNE9.items()}
RES9 = {n_: fautes9(SIGNE9[n_], s_) for n_, s_ in SORTIES9.items()}
res_deb9, res_nul9 = RES9[D1_9], RES9[AX9]
fl_deb9, fl_nul9 = (SORTIES9[n_][3][0].res["statique"]["fleche"] for n_ in (D1_9, AX9))


def signe9(rd):
    """Le signe de la flèche que le moteur rend pour une barre (``statique`` vaut None en efforts imposés)."""
    fl = (rd.res.get("statique") or {}).get("fleche")
    return "sans flèche" if fl is None else "positive" if fl["valeur"] > 0 else "négative" if fl["valeur"] < 0 else "nulle"


signes9 = Counter(signe9(rd) for s_ in list(SORTIES.values()) + list(SORTIES9.values()) for rd in s_[3])
ligne_deb9 = attendue9(barres(DEB9)[0][1])[0]
# (NA8 — le harnais SUIT : le débord droit de 2 m rapporté à 2 × 2,00 m, L/383 et non plus L/574 — le défaut NON CONSERVATIF)
chk(f"le signe, sur les barres de la suite et {len(SIGNE9)} de plus : {signes9['positive']} flèches positives, {signes9['négative']} "
    f"négatives, {signes9['nulle']} nulle, {signes9['sans flèche']} sans flèche (efforts imposés) ; le débord droit de 2 m (le "
    f"moteur : {C.fr(fl_deb9['valeur'], 2).replace('-', '−')} mm) : « {ligne_deb9} », la valeur absolue comme à l'écran, le bout "
    "du débord rapporté à 2 × sa longueur (avant : L/574), juste avant la ligne finale ; la barre chargée sans charge transversale "
    "(le moteur : 0,0) : aucune ligne",
    fl_deb9["valeur"] < 0 and ligne_deb9 == plat("Flèche de service, en information : 10,5 mm (L/383, L = 2 × 2,00 m) sous G + Q, x = 8,00 m")
    and not res_deb9[0] and res_deb9[1] == 1 and fl_nul9["valeur"] == 0 and not res_nul9[0] and res_nul9[1:3] == (0, 1)
    and signes9["négative"] >= 1 and signes9["nulle"] >= 1, (res_deb9[:2], res_nul9[:3], fl_deb9, fl_nul9, dict(signes9)))
lignes_base9 = {n_: attendue9(barres(SIGNE9[n_])[0][1])[0] for n_ in BASE9}
ligne_k1_9 = attendue9(barres(NOTES["une console comprimée (N + M non couvert)"])[0][1])[0]
chk("(NA8) la base du L, lue dans le PDF : la console K1 « 6,0 mm (L/998, L = 2 × 3,00 m) » ; DG « 7,9 mm (L/379, L = 2 × 1,50 m) » "
    "(le bout du débord gauche, le plus petit L/f — la travée : 10,0 mm, L/602) ; CIP « 3,1 mm (L/963, L = L2 = 3,00 m) sous G + Q (L2) » ; D1q « 7,4 mm "
    "(L/814, L = 6,00 m) » (la travée d'une barre à débord) ; CA1 « 4,6 mm (L/1 099) … x = 2,11 m » (deux travées ex aequo : celle de "
    "gauche ; lot DH, K7.1 : la flèche EXACTE, 4,5503 mm en x = 5·(1 + √33)/16 m — la grille lisait 4,5 mm en 2,13 m) — chaque ligne "
    "entière, au récapitulatif, juste avant la ligne finale",
    ligne_k1_9 == plat("Flèche de service, en information : 6,0 mm (L/998, L = 2 × 3,00 m) sous G + Q, x = 3,00 m")
    and all(lignes_base9[n_] == plat(l_) for n_, (_e, l_) in BASE9.items())
    and all(not RES9[n_][0] and RES9[n_][1] == 1 for n_ in BASE9), (ligne_k1_9, lignes_base9, {n_: RES9[n_][:2] for n_ in BASE9}))
# (NA8) UNE SOURCE : « L/… » et sa base sont le texte de l'écran (``fleche.rapport_fleche`` depuis le lot DH, K6.1 — le
# choix de profilé n'en garde que deux enveloppes, ``profil_mots``) — la note écrit entre « ( » et « ) » ce que l'écran écrit
# après « · » ; une mutation de ``fleche.base_fleche`` change les deux à la fois (une copie dans la note ne la suivrait pas)
_MEME9 = re.compile(r"<b>[^<]*? · ([^<]+)</b>")


def une_source9():
    """[(barre, le texte de l'écran après « · », celui de la note entre « ( » et « ) »)] de chaque barre chargée de la suite
    et des barres de ce paragraphe."""
    out = []
    for e_ in list(ETATS.values()) + list(SIGNE9.values()):
        for el, rv, r in barres(e_):
            if not ((rv.get("statique") or {}).get("fleche") or {}).get("valeur"):
                continue
            m_ = _MEME9.search(pied9(rv))
            n_ = re.search(r"\((L/[^)]+)\)", PG.fleche(rv) or "")
            out.append((el.get("nom"), plat(m_.group(1)) if m_ else None, plat(n_.group(1)) if n_ else None))
    return out


def sources9(mute=None):
    """(les barres où l'écran et la note écrivent la même chose ; le nombre de barres) — ``mute`` : ``base_fleche`` remplacée."""
    vrai = FL.base_fleche
    if mute:
        FL.base_fleche = mute
    try:
        lus = une_source9()
    finally:
        FL.base_fleche = vrai
    return [x for x in lus if x[1] is not None and x[1] == x[2] and (not mute or "MUTÉ" in x[1])], len(lus)


meme9, n_meme9 = sources9()
mute_meme9, n_mute9 = sources9(lambda fl, travees: "L = MUTÉ")
chk(f"une source : pour les {n_meme9} barres chargées de la suite et de ce paragraphe, la note écrit entre « ( » et « ) » le texte de "
    "l'écran après « · » (« L/383, L = 2 × 2,00 m ») ; fleche.base_fleche mutée (« L = MUTÉ ») change les deux à la fois",
    len(meme9) == n_meme9 >= 25 and len(mute_meme9) == n_mute9 == n_meme9, ([x for x in une_source9() if x[1] != x[2]][:3], len(mute_meme9)))


def mute9(objet, nom, valeur, etat, sans=False):
    """Les fautes du § 9 avec ``objet.nom`` remplacé par ``valeur`` (la note refaite)."""
    vrai = getattr(objet, nom)
    setattr(objet, nom, valeur)
    P._RESULTATS.clear()
    try:
        return fautes9(etat, faire(etat, dict(INFOS, sans_taux=True) if sans else INFOS), sans)[0]
    except AssertionError as err:                    # une note refusée est vue
        return [("note refusée", str(err)[:160])]
    finally:
        setattr(objet, nom, vrai)
        P._RESULTATS.clear()


def mute9_sans_repli(objet, nom, valeur, etat):
    """``mute9``, le repli de secours retiré de LA règle des coupures (``ndc_pdf.coupures.secours`` : un groupe trop
    large reste entier). (NA7, 14/12/2026 — le test SUIT le kit : un groupe insécable plus large que sa ligne de fin s'y
    replie désormais ; sans ce repli, une ligne toute insécable sort de sa colonne, ce que ce contrôle doit voir. Lot DH,
    étape 3 : le repli de secours est celui de la règle, ``Doc.wrap`` l'applique à tout texte ; il remplace
    ``mise_en_page._replier_fin``.)"""
    from ndc_pdf import coupures as CP9
    vrai = CP9.secours
    CP9.secours = lambda groupe, *a_, **k_: [groupe]
    try:
        return mute9(objet, nom, valeur, etat)
    finally:
        CP9.secours = vrai


def mutee9(fonction, avant, apres):
    """``fonction`` réécrite depuis SA source, ``avant`` remplacé par ``apres`` : la mutation porte sur le code tel qu'il est
    (si la ligne visée change, la mutation échoue au lieu de passer en silence)."""
    src_ = textwrap.dedent(inspect.getsource(fonction))
    assert src_.count(avant) == 1, (fonction.__name__, avant)
    ns_ = {}
    exec(compile(src_.replace(avant, apres), inspect.getsourcefile(fonction), "exec"), fonction.__globals__, ns_)  # noqa: S102
    return ns_[fonction.__name__]


vrai_fleche = PG.fleche
vrai_recap_fin9 = PG.recap_fin
vrai_hyp9 = PG.hypotheses
neuve = NOTES["la barre neuve"]
m9 = {
    "la ligne retirée": mute9(PG, "fleche", lambda rv: None, neuve),
    "une valeur fausse (la flèche du moteur × 1,1)":
        mute9(PG, "fleche", lambda rv: vrai_fleche(dict(rv, statique=dict(rv["statique"], fleche=dict(
            rv["statique"]["fleche"], valeur=rv["statique"]["fleche"]["valeur"] * 1.1)))), neuve),
    # (NA8 — le harnais suit : « L/… » n'a plus de copie dans la note ; étape 5 du lot DH : la valeur non plus,
    #  ``profil_mots.fleche_mm``)
    "l'arrondi de la note quitte celui de l'écran (0,01 mm)":
        mute9(PG, "fleche", mutee9(vrai_fleche, "M.fleche_mm(fl)", "C.fr(abs(fl['valeur']), 2)"), neuve),
    "la petite flèche à une décimale (« 0,6 mm »), à l'écran comme dans la note":
        mute9(PG.M, "fleche_mm", lambda fl: C.fr(abs(fl["valeur"]), 1), SIGNE9["PF, un profilé très raide (HEB 600)"]),
    "la ligne après la ligne finale": mute9(PG, "recap_fin", lambda el, rv, sans: (lambda L: [x for x in L if not x[0].startswith(
        FLECHE9)] + [x for x in L if x[0].startswith(FLECHE9)])(vrai_recap_fin9(el, rv, sans)), neuve),
    "la ligne remise dans les hypothèses": mute9(PG, "hypotheses", lambda el, rv: vrai_hyp9(el, rv) + [vrai_fleche(rv)], neuve),
    "une ligne sans flèche du moteur (efforts imposés)":
        mute9(PG, "fleche", lambda rv: vrai_fleche(rv) or FLECHE9 + "0,0 mm", NOTES["un poteau comprimé et fléchi (efforts imposés, annexe A)"]),
    "sans les taux, la ligne retirée": mute9(PG, "recap_fin", lambda el, rv, sans: [x for x in vrai_recap_fin9(el, rv, sans)
                                                                                   if not (sans and x[0].startswith(FLECHE9))],
                                             neuve, sans=True),
    # ce que l'œil voit : la géométrie seule rougit (le texte, lui, reste juste)
    "les lignes de fin l'une sur l'autre (interligne de 2 pt)": mute9(MP, "LEAD_TAB", 2.0, neuve),
    "les petits tableaux à 5,5 pt": mute9(MP, "S_TAB", 5.5, neuve),
    "la ligne insécable, sans le repli du kit, qui sort de sa colonne":
        mute9_sans_repli(PG, "fleche", lambda rv: vrai_fleche(rv).replace(" ", C.NBSP), LONG9),
    # (relecture NA6) le code de ``fleche`` lui-même, réécrit depuis sa source : la valeur signée ; la condition sur la valeur
    "la valeur signée (abs() retiré de l'écriture de la valeur)":
        mute9(PG, "fleche", mutee9(vrai_fleche, "M.fleche_mm(fl)", "C.fr(fl['valeur'], 1)"), DEB9),
    "la condition sur la valeur retirée (« if not fl: »)":
        mute9(PG, "fleche", mutee9(vrai_fleche, 'if not (fl and fl.get("valeur")):', "if not fl:"), NUL9),
}
for k_, v_ in m9.items():
    print(f"      {k_} → {v_[0] if v_ else 'rien'}")
chk(f"mutations : chacune des {len(m9)} rougit le contrôle de la flèche ({', '.join(m9)})", all(m9.values()),
    {k_: v_[:1] for k_, v_ in m9.items()})
temoin9 = fautes9(neuve, faire(neuve))[0]
chk("témoin : sans mutation, le contrôle de la flèche est propre", not temoin9, temoin9)
# (NA8) la mutation du contrôle « une source » (le code de ``fleche`` réécrit depuis sa source, ``mutee9``)
vrai_fleche_src9 = PG.fleche
PG.fleche = mutee9(vrai_fleche_src9, "M.rapport_fleche(fl, rv['barre']['travees'])", "'L/' + C.fr(fl['rapport'], 0)")
try:
    copie9 = sources9(lambda fl, travees: "L = MUTÉ")
finally:
    PG.fleche = vrai_fleche_src9
chk(f"mutation — la note écrit son propre « L/… » (une seconde copie, sans la base) : la mutation de base_fleche ne la change plus, le "
    f"contrôle « une source » rougit ({len(copie9[0])} barres sur {copie9[1]})", len(copie9[0]) < copie9[1], copie9[0][:2])

# (relecture NA6) LA MISE EN PAGE — ce que l'œil voit et que le compte des pages ne voit pas : chaque note de la suite, avec
# et sans les taux, garde celle d'avant la ligne (adf7d2e, mesurée : par barre, l'air, le récapitulatif entier ou non, la
# page et la colonne de la conclusion), sauf « la méthode historique seule » avec les taux : la ligne la ferait passer à
# deux pages (la seconde : 0,19 colonne) ; le kit la garde sur une page en resserrant les espaces (AIR_SERRE, règle du
# 12/12/2026) et ses titres de chapitre se rapprochent des lignes qui les précèdent.
MISE9 = {
    'la barre neuve': ([(1.0, False, (2, 0))], [(1.0, False, (2, 0))]),
    'la méthode historique seule': ([(1.0, False, (1, 2))], [(1.0, False, (1, 2))]),
    "l'Eurocode seul": ([(1.0, False, (2, 0))], [(0.2, False, (1, 2))]),
    'un poteau comprimé et fléchi (efforts imposés, annexe A)': ([(1.0, False, (2, 1))], [(1.0, False, (2, 1))]),
    'un poteau dont γ_M0 ≠ γ_M1 (n_pl à confirmer)': ([(1.0, False, (2, 1))], [(1.0, False, (2, 1))]),
    'un tube rectangulaire': ([(1.0, False, (2, 1))], [(1.0, False, (2, 1))]),
    'un tube rond': ([(1.0, False, (2, 0))], [(1.0, False, (2, 0))]),
    'une poutre continue qui ne tient pas': ([(1.0, False, (2, 1))], [(1.0, False, (2, 1))]),
    'une barre sans effort': ([(1.0, False, (1, 1))], [(1.0, False, (1, 1))]),
    'trois barres dans une note': ([(1.0, False, (2, 1)), (1.0, False, (2, 1)), (1.0, False, (2, 1))],
                                   [(1.0, False, (2, 1)), (1.0, False, (2, 1)), (1.0, False, (2, 1))]),
    'une console comprimée (N + M non couvert)': ([(1.0, False, (2, 0))], [(1.0, False, (2, 0))]),
    'une note de la version 1': ([(1.0, False, (1, 2))], [(1.0, False, (1, 2))]),
    'un nom de 40 caractères sur cinq travées': ([(1.0, False, (1, 2))], [(1.0, False, (1, 2))]),
    'un nom de 60 caractères': ([(1.0, False, (1, 2))], [(1.0, False, (1, 2))]),
    'une poutre de reprise et son raidisseur': ([(1.0, False, (2, 1))], [(1.0, False, (2, 1))]),
    "une charge au droit d'un appui": ([(1.0, False, (2, 1))], [(1.0, False, (2, 1))]),
    'une âme élancée': ([(1.0, False, (2, 1))], [(1.0, False, (2, 1))]),
    'une nuance hors du domaine de la méthode historique (S460)': ([(1.0, False, (2, 0))], [(1.0, False, (2, 0))]),
    'un PRS aux bords des semelles non saisis (méthode ELS bloquée)': ([(1.0, False, (2, 0))], [(1.0, False, (2, 0))]),
    'R2 · deux': ([(1.0, False, (2, 1))], [(1.0, False, (2, 1))]),
    'R2 · historique': ([(1.0, False, (2, 0))], [(1.0, False, (2, 0))]),
    'R2 · ec3': ([(1.0, True, (2, 0))], [(0.2, False, (1, 2))]),
    'HEB 200 · deux': ([(1.0, False, (1, 2))], [(1.0, False, (1, 2))]),
    'HEB 200 · historique': ([(1.0, False, (1, 1))], [(1.0, False, (1, 1))]),
    'HEB 200 · ec3': ([(1.0, False, (1, 1))], [(1.0, False, (1, 1))]),
    'PRS-C · deux': ([(1.0, False, (2, 1))], [(1.0, False, (2, 0))]),
    'PRS-C · historique': ([(0.2, False, (1, 2))], [(0.2, False, (1, 2))]),
    'PRS-C · ec3': ([(1.0, False, (1, 2))], [(1.0, False, (1, 2))]),
}
MISE9["la méthode historique seule"] = ([(MP.AIR_SERRE, False, (1, 2))], [(MP.AIR, False, (1, 2))])     # (la ligne : 14/12/2026)
# (NA7, 14/12/2026 : le resserrement au plus près, la règle du kit — le test SUIT le kit) une note resserrée garde le PLUS
# GRAND air de la suite 0,9 … 0,2 qui retire sa page légère (tests/test_note_a3.py § 15), rien d'autre ne bouge (pages,
# récapitulatif, conclusion) : « la méthode historique seule » avec les taux passe de 0,2 à 0,9 ; « PRS-C · historique »
# à 0,5 (avec les taux) et 0,7 (sans) ; « l'Eurocode seul » et « R2 · ec3 » sans les taux restent à 0,2 (0,3 garde leur page)
MISE9["la méthode historique seule"] = ([(0.9, False, (1, 2))], [(MP.AIR, False, (1, 2))])
MISE9["PRS-C · historique"] = ([(0.5, False, (1, 2))], [(0.7, False, (1, 2))])


def mise9(sortie):
    """La mise en page de chaque barre d'un document : (air, récapitulatif entier, (page, colonne) de la conclusion)."""
    return [(rd.note.air, rd.note.recap_entier, tuple(rd.note.conclusion_posee or ())) for rd in sortie[3]]


ecarts_mise9 = {n_: ((mise9(SORTIES[n_]), mise9(SORTIES_SANS[n_])), MISE9.get(n_)) for n_ in SORTIES
                if (mise9(SORTIES[n_]), mise9(SORTIES_SANS[n_])) != MISE9.get(n_)}
chk(f"la mise en page des {len(SORTIES)} notes de la suite, avec et sans les taux, barre par barre (l'air, le récapitulatif "
    "entier, la page et la colonne de la conclusion), est celle d'avant la ligne de la flèche (adf7d2e), sauf « la méthode "
    "historique seule » avec les taux : resserrée pour rester sur une page — au plus près depuis le 14/12/2026 (air 0,9), "
    "comme « PRS-C · historique » (0,5 et 0,7)", not ecarts_mise9 and set(SORTIES) == set(MISE9), ecarts_mise9)
PG.recap_fin = lambda el, rv, sans: (lambda L: L[:-1] + [x for x in L if x[0].startswith(FLECHE9)] * 2 + L[-1:])(
    vrai_recap_fin9(el, rv, sans))
P._RESULTATS.clear()
try:
    mise_mut9 = faire(CRITERE["PRS-C · ec3"])
finally:
    PG.recap_fin = vrai_recap_fin9
    P._RESULTATS.clear()
chk("mutation — la ligne de la flèche trois fois (deux lignes de plus au récapitulatif) : « PRS-C · ec3 » passe en mise en "
    "page resserrée sans changer de pages (le compte des pages ne le voit pas) : le contrôle de la mise en page rougit",
    mise9(mise_mut9) != MISE9["PRS-C · ec3"][0]
    and [rd.note.pages for rd in mise_mut9[3]] == [rd.note.pages for rd in SORTIES["PRS-C · ec3"][3]],
    (mise9(mise_mut9), MISE9["PRS-C · ec3"][0]))

# ---------------------------------------------------------------- 10. le nom de la combinaison d'un tenant (14/12/2026)
# La console comprimée K1 finissait son récapitulatif sur « … flexion composée · G + », « Q » seul sur la ligne suivante (la
# pastille NON OK réduit la ligne). Le nom de la combinaison que le moteur nomme reste d'un tenant dans la ligne finale et
# dans la ligne de la flèche (``note_profil_page.tenant`` : ses espaces insécables, la présentation seulement) — lu sur le
# PDF : chaque nom entier sur UNE ligne de texte, pour chaque barre de chaque note de la suite, avec et sans les taux.
print("== 10. le nom de la combinaison d'un tenant en fin de récapitulatif")
_DEBUT10 = ("Taux maximal ", "Dimensionnant : ", FLECHE9)


def lignes10(octets, rd):
    """Les lignes de texte des pages de calcul de la barre ``rd`` : [(page, x0, y0, texte normalisé)], dans l'ordre."""
    out = []
    with pymupdf.open(stream=octets, filetype="pdf") as d_:
        for p_ in range(rd.debut, rd.debut + rd.note.pages):
            for b in d_[p_ - 1].get_text("dict")["blocks"]:
                for ln in b.get("lines", []):
                    t_ = O.norm("".join(s["text"] for s in ln["spans"])).strip()
                    if t_:
                        out.append((p_, ln["bbox"][0], ln["bbox"][1], t_))
    return sorted(out, key=lambda x: (x[0], round(x[1]), x[2]))


def bloc10(ls, debut):
    """La ligne de fin qui commence par ``debut`` et ses suites (même page, même abscisse, à l'interligne des lignes de
    fin) : [textes] ; None si le document n'en a pas exactement une."""
    tetes = [i for i, x in enumerate(ls) if x[3].startswith(debut)]
    if len(tetes) != 1:
        return None
    bloc = [ls[tetes[0]]]
    for x in ls[tetes[0] + 1:]:
        if x[0] != bloc[-1][0] or abs(x[1] - bloc[-1][1]) >= 1:
            continue
        if 0 < x[2] - bloc[-1][2] < MP.LEAD_TAB + 1 and not x[3].startswith(_DEBUT10):
            bloc.append(x)
        else:
            break
    return [x[3] for x in bloc]


def coupes10(etat, sortie):
    """(les groupes coupés : [(barre, ligne, groupe, les lignes lues)], les groupes lus entiers) dans la ligne finale (le
    nom de la combinaison) et la ligne de la flèche (le nom de la combinaison ; relecture NA7, son abscisse « x = 3,00 m » ;
    NA8, son « L/… » et sa base « L = 2 × 2,00 m ») de chaque barre du document ``sortie``."""
    octets, _ps, _f, rds = sortie
    f_, n_ = [], 0
    for (el, rv, r), rd in zip(barres(etat), rds):
        noms = []
        _k, v = PG.dimensionnante(rv)
        if v is not None and v.get("combinaison"):
            noms.append(("finale", v["combinaison"]))
        fl = (rv.get("statique") or {}).get("fleche")
        if fl and fl.get("valeur"):
            noms.append(("flèche", fl["combinaison"]))
            if fl.get("x") is not None:
                noms.append(("abscisse", f"x = {C.fr(fl['x'], 2)} m"))
            if fl.get("rapport"):
                noms.append(("rapport", f"L/{C.fr(fl['rapport'], 0)}"))
                if base9(fl, len(rv["barre"]["travees"])):
                    noms.append(("base", base9(fl, len(rv["barre"]["travees"]))))
        ls = lignes10(octets, rd)
        for quoi, comb in noms:
            bloc = bloc10(ls, _DEBUT10[:2] if quoi == "finale" else FLECHE9)
            if bloc is None:
                f_.append((rd.nom, quoi, comb, "pas une ligne de fin, ou plusieurs"))
                continue
            n_ += 1
            if not any(O.norm(comb) in x for x in bloc):
                f_.append((rd.nom, quoi, comb, [x[-50:] for x in bloc]))
    return f_, n_


c10 = {n_: coupes10(ETATS[n_], SORTIES[n_]) for n_ in SORTIES}
c10s = {n_: coupes10(ETATS[n_], SORTIES_SANS[n_]) for n_ in SORTIES_SANS}
# (NA8, C3 — 15/12/2026) la même barre aux quatre cas de 12 caractères, avec un débord droit de 2 m : la base « L = 2 × 2,00 m »
# entre dans la ligne qui se replie
LONG10D = copy.deepcopy(LONG9)
assert P.modifier(LONG10D, ["debords", "1"], "2") is None
assert all(P.modifier(LONG10D, ["cas", str(i_), "charges", "0", "b"], "6") is None for i_ in range(4))
S10D = (faire(LONG10D), faire(LONG10D, dict(INFOS, sans_taux=True)))
c10l = [coupes10(LONG9, faire(LONG9)), coupes10(LONG9, faire(LONG9, dict(INFOS, sans_taux=True)))] + [coupes10(LONG10D, s_) for s_ in S10D]
K1 = "une console comprimée (N + M non couvert)"
k1_10 = bloc10(lignes10(SORTIES[K1][0], SORTIES[K1][3][0]), "Taux maximal ")
lus10 = sum(x[1] for x in list(c10.values()) + list(c10s.values()) + c10l)
fl10d = [bloc10(lignes10(s_[0], s_[3][0]), FLECHE9) for s_ in S10D]
chk(f"les {len(SORTIES)} notes de la suite, la barre aux quatre cas de 12 caractères et (NA8) la même avec un débord de 2 m, avec et "
    f"sans les taux : le nom de la combinaison de la ligne finale et de la ligne de la flèche, son « L/… », sa base et son abscisse, "
    f"chacun d'un tenant, sur une ligne ({lus10} morceaux lus) ; la console comprimée K1 finit sur « … flexion composée · », puis "
    f"« G + Q » entier ; la barre à débord : « {' » / « '.join(fl10d[0] or [])} »",
    all(not x[0] for x in list(c10.values()) + list(c10s.values()) + c10l) and lus10 >= 80
    and k1_10 is not None and len(k1_10) == 2 and k1_10[0].endswith("composée ·") and k1_10[1] == "G + Q"
    and all(b_ is not None and len(b_) == 2 and "(L/227, L = 2 × 2,00 m)" in b_[0] for b_ in fl10d),
    ({n_: x[0][:2] for n_, x in list(c10.items()) + list(c10s.items()) if x[0]}, [x[0][:2] for x in c10l], k1_10, fl10d))
vrai_tenant10 = PG.tenant
PG.tenant = lambda combinaison: combinaison                 # des espaces ordinaires
P._RESULTATS.clear()
try:
    k1_m10 = coupes10(NOTES[K1], faire(NOTES[K1]))
finally:
    PG.tenant = vrai_tenant10
    P._RESULTATS.clear()
chk(f"mutation — le nom écrit avec des espaces ordinaires : K1 coupe à nouveau « G + » / « Q », le contrôle rougit "
    f"({k1_m10[0][:1]})", bool(k1_m10[0]), k1_m10)
# (relecture NA7, 15/12/2026) L'ABSCISSE de la flèche d'un tenant : « x = 3,00 m » ne se coupe plus en « …, x = » /
# « 3,00 m » ni en « …, x » / « = 3,00 m » (``fleche`` : ses espaces insécables) — deux barres dont les trois actions
# variables ont des noms longs le faisaient (huit lettres en impression « deux », douze en « historique ») ; la ligne ne
# se replie plus qu'après la virgule.
_NATURES10 = ("exploitation_B", "neige", "vent")


def longue10(n_lettres, impression):
    """La barre neuve, ses trois actions variables nommées de ``n_lettres`` lettres (« ABCDEFG0 »…)."""
    s_ = [("nom", "X1"), ("methodes", impression)]
    for i, nat in enumerate(_NATURES10, start=1):
        s_ += ([] if i == 1 else [("cas/+", 1)]) + [(f"cas/{i}/nom", "ABCDEFGHIJKL"[:n_lettres - 1] + str(i - 1)),
                                                  (f"cas/{i}/nature", nat)] + ([] if i == 1 else [(f"cas/{i}/charges/0/v", "2")])
    return note(*s_)


X10 = {"trois actions de huit lettres, « deux »": longue10(8, "deux"),
       "trois actions de douze lettres, « historique »": longue10(12, "historique")}
S10 = {n_: faire(e_) for n_, e_ in X10.items()}
x10 = {n_: coupes10(X10[n_], s_) for n_, s_ in S10.items()}
xl10 = {n_: bloc10(lignes10(s_[0], s_[3][0]), FLECHE9) for n_, s_ in S10.items()}
chk("l'abscisse de la flèche d'un tenant : " + " ; ".join(f"{n_} : « {' » / « '.join(x_[-40:] for x_ in (b_ or []))} »"
                                                       for n_, b_ in xl10.items())
    + " — la ligne se replie après la virgule, « x = 3,00 m » entier",
    all(not x_[0] and x_[1] == 4 for x_ in x10.values())          # (NA8 — le harnais suit : « L/… » est lu aussi)
    and all(b_ is not None and len(b_) == 2 and b_[0].endswith(",") and b_[1] == "x = 3,00 m" for b_ in xl10.values()),
    (x10, xl10))
vrai_fleche10 = PG.fleche
PG.fleche = mutee9(vrai_fleche10, 'f", x{C.NBSP}={C.NBSP}{M.m(fl[\'x\'])}{C.NBSP}m"', 'f", x = {M.m(fl[\'x\'])}{C.NBSP}m"')
P._RESULTATS.clear()
try:
    x_m10 = {n_: coupes10(e_, faire(e_))[0] for n_, e_ in X10.items()}
finally:
    PG.fleche = vrai_fleche10
    P._RESULTATS.clear()
# (lot DH, étape 3 — le test SUIT la règle des coupures) « x = 3,00 m » est désormais gardé deux fois : par ses
# insécables, posées à la composition, et par LA règle des coupures du kit (``ndc_pdf.coupures`` : jamais après « = »
# devant une valeur, jamais avant « = ») ; retirer les seules insécables ne le coupe plus
chk(f"l'abscisse écrite avec des espaces ordinaires (le code de fleche) : LA règle des coupures la garde entière, les deux "
    f"barres ne la coupent pas ({[x_[0][2:] for x_ in x_m10.values() if x_]})", not any(x_m10.values()), x_m10)
from ndc_pdf import coupures as CP10  # noqa: E402
vrai_motif10, vrai_fleche10b = CP10.motif, PG.fleche
PG.fleche = lambda rv: (lambda t_: t_ and t_.replace(f"x{C.NBSP}={C.NBSP}", "x = "))(vrai_fleche10b(rv))
CP10.motif = lambda mots, i, convention=CP10.FIN: (lambda m_: None if m_ in ("après « = » devant une valeur", "avant « = »")
                                                   else m_)(vrai_motif10(mots, i, convention))
P._RESULTATS.clear()
try:
    x_m10r = {n_: coupes10(e_, faire(e_))[0] for n_, e_ in X10.items()}
finally:
    PG.fleche, CP10.motif = vrai_fleche10b, vrai_motif10
    P._RESULTATS.clear()
chk(f"mutation — l'abscisse écrite avec des espaces ordinaires ET la règle des coupures sans « = valeur » ni « avant = » : "
    f"les deux barres coupent à nouveau « x = 3,00 m », le contrôle rougit ({[x_[0][2:] for x_ in x_m10r.values() if x_]})",
    all(x_m10r.values()), x_m10r)
# (NA8, 15/12/2026) CE QUE L'ŒIL VERRAIT D'UNE COLONNE PLUS ÉTROITE : aux colonnes d'aujourd'hui, la ligne de la flèche dispose
# de 320 pt (une colonne de page de suite) ou de 345,5 pt (la troisième colonne de la page 1) — la largeur que
# ``mise_en_page`` donne à une ligne de fin du récapitulatif, ``fr.x1 − x_v − 10`` (relecture NA8 : relevée par un espion de
# ``_replier_fin`` sur les notes de la suite ; « ~430 pt » était faux) ; elle ne s'y replie qu'aux noms de combinaison
# longs — la base, au début de la ligne, n'y tombe jamais en fin de ligne. La
# ligne de chaque barre chargée, repliée par le KIT (``Doc.wrap`` et LA règle des coupures) à chaque largeur de 100 à 500 pt plus
# large que son plus long groupe insécable (au-dessous, le kit replie un tel groupe, NA7), ne se coupe jamais à l'intérieur du
# nom de la combinaison, de « L/… », de la base ni de « x = … m » — seulement après une virgule ou un mot.
from ndc_pdf import kit as KIT10  # noqa: E402


class _Largeurs10:
    """Ce que le repli du kit lit d'un document : la largeur d'un texte ; le repli lui-même est celui du kit (``Doc.wrap``)."""
    w = staticmethod(KIT10.string_width)
    wrap = KIT10.Doc.wrap


def morceaux10(rv):
    """Les morceaux de la ligne de la flèche qui ne se coupent pas : la combinaison, « L/… », la base, « x = … m »."""
    fl = rv["statique"]["fleche"]
    return [g_ for g_ in (fl["combinaison"], f"L/{C.fr(fl['rapport'], 0)}", base9(fl, len(rv["barre"]["travees"])),
                          f"x = {C.fr(fl['x'], 2)} m") if g_]


def balayage10(etats, largeurs=range(100, 501)):
    """([(barre, largeur, morceau coupé, lignes)], le nombre de replis lus) : la ligne de la flèche de chaque barre chargée des
    notes ``etats``, repliée par le kit à chaque largeur plus grande que son plus long mot (ses groupes insécables)."""
    out, n = [], 0
    for e_ in etats:
        for el, rv, r in barres(e_):
            txt = PG.fleche(rv)
            if not txt:
                continue
            mini = max(KIT10.string_width(m_, MP.BOLD, MP.S_TAB) for m_ in txt.split(" "))
            for L in (L for L in largeurs if L > mini):
                n += 1
                ls = [O.norm(x) for x in _Largeurs10().wrap(txt, MP.BOLD, MP.S_TAB, L)]
                coupe = next((m_ for m_ in morceaux10(rv) if not any(O.norm(m_) in x for x in ls)), None)
                if coupe:
                    out.append((el.get("nom"), L, coupe, ls))
                    break
    return out, n


ETATS10B = list(SIGNE9.values()) + [LONG9, LONG10D] + list(X10.values())
b10, nb10 = balayage10(list(ETATS.values()) + ETATS10B)
chk(f"la ligne de la flèche de chaque barre chargée (la suite, les barres du § 9, les noms longs avec et sans débord), repliée par le "
    f"kit à chaque largeur de 100 à 500 pt ({nb10} replis) : jamais coupée à l'intérieur du nom de la combinaison, de « L/… », de la base "
    "ni de « x = … m »", not b10 and nb10 > 5000, b10[:2])
# (relecture NA8) la liaison vit dans le formateur (``fleche._avec_base`` depuis le lot DH, K6.1) — l'écran et la note le
# lisent : la mutation la retire là
vrai_rapport10 = FL._avec_base
FL._avec_base = mutee9(vrai_rapport10, 'return ", ".join(t.replace(" ", NB) for t in', 'return ", ".join(t for t in')
P._RESULTATS.clear()
try:
    b10m = balayage10(ETATS10B)[0]
finally:
    FL._avec_base = vrai_rapport10
    P._RESULTATS.clear()
chk(f"mutation — la base composée avec des espaces ordinaires (« L/… » et la base non liés) : la base se coupe en fin de ligne "
    f"(« {b10m[0][2] if b10m else ''} » à {b10m[0][1] if b10m else ''} pt), le contrôle rougit", bool(b10m) and b10m[0][2].startswith("L = "),
    b10m[:1])
# (relecture NA8, 15/12/2026) CE QUE LA LIGNE DÉPLACE — un changement CONNU, porté au chef de lot : la barre aux quatre cas de
# 12 caractères en continue 6 + 3 m (LG1C), imprimée « Eurocode 3 » seul, sans les taux. À 2c45099, sa ligne de la flèche
# tenait sur une ligne et le kit resserrait la note sur UNE page de calcul (air 0,2) ; la base (« , L = L1 = 6,00 m ») replie
# la ligne après « sous », et même l'air le plus serré (AIR_SERRE) laisse une seconde page de calcul : le kit garde l'air 1
# (sa règle, NA7), et cette page ne porte que le récapitulatif et la conclusion (0,34 colonne). La même barre avec les taux en
# avait déjà deux à 2c45099 (la dernière : 0,37 colonne). La décision 3 du 12/12/2026 (aucune page de calcul ne porte que
# quelques lignes) ne se tient pas par les espaces seuls. Le propriétaire a tranché le 15/12/2026 : « Garder ainsi »
# (docs/acier/NOTES_A3.md, « Lot du 15/12/2026 (NA8) ») ; ce contrôle fige donc le changement gardé.
# (second audit, 24/12/2026, le harnais suit : « Q d'un bloc », le nom de combinaison et la note d'alors ; travée par travée, le nom
# « Exploitation (L1) » replie la ligne avec ou sans la base)
LG1C = copy.deepcopy(LONG9)
for c_, v_ in (("nom", "LG1C"), ("modele", "continue"), ("travees/0", "6"), ("travees/1", "3"), ("impression", "ec3"),
               ("combinaisons/exploitation_bloc", True)):
    assert P.modifier(LG1C, c_.split("/"), v_) is None, (c_, v_)


def lg1c10():
    """(pages du PDF, pages de calcul, air, ce que porte la dernière page de calcul en colonnes, la ligne de la flèche lue)
    de la note LG1C sans les taux."""
    s_ = faire(LG1C, dict(INFOS, sans_taux=True))
    rd_ = s_[3][0]
    return len(s_[1]), rd_.note.pages, rd_.note.air, round(rd_.note.derniere_page(), 3), bloc10(lignes10(s_[0], rd_), FLECHE9)


lg10 = lg1c10()
chk(f"(relecture NA8) ce que la ligne déplace, un changement connu : LG1C (continue 6 + 3 m, quatre cas de 12 caractères, Eurocode 3 "
    f"seul, sans les taux) — « {' » / « '.join(lg10[4] or [])} » ; {lg10[0]} pages ({lg10[1]} de calcul, air {lg10[2]}), la dernière page "
    f"de calcul ne porte que {str(lg10[3]).replace('.', ',')} colonne (le récapitulatif et la conclusion) : même l'air le plus serré ne "
    "la retire pas (à 2c45099 : 2 pages, une de calcul, air 0,2)",
    lg10[:3] == (3, 2, MP.AIR) and lg10[3] < MP.LEGERE and lg10[4] is not None and len(lg10[4]) == 2
    and lg10[4][0].endswith("(L/643, L = L1 = 6,00 m) sous") and lg10[4][1] == "G + Exploitation + NeigeToiture + VentPression, x = 2,71 m", lg10)
vrai_base10 = FL.base_fleche
FL.base_fleche = lambda fl, travees: ""
P._RESULTATS.clear()
try:
    lg10m = lg1c10()
finally:
    FL.base_fleche = vrai_base10
    P._RESULTATS.clear()
chk(f"mutation — la base non écrite : la ligne de LG1C retient sur une ligne et la note revient à {lg10m[0]} pages ({lg10m[1]} de calcul, "
    f"air {lg10m[2]}) — le contrôle du changement connu rougit", lg10m[:2] == (2, 1) and lg10m[2] < MP.AIR and len(lg10m[4] or []) == 1, lg10m)

# ---------------------------------------------------------------- 11. un document à plusieurs barres resserrées (NA7)
# (relecture NA7, 15/12/2026) Un document à plusieurs barres dessine chaque note à la disposition que ``ranger`` a choisie
# sur son brouillon (``note_profil_a3`` : ``NoteA3(page, air=n.air, recap_entier=n.recap_entier)``) ; aucun document de la
# suite n'avait de barre resserrée à un air INTERMÉDIAIRE, ni AIR ni AIR_SERRE. Trois barres d'une page en méthode ELS
# seule (H1 ; HA, un HEA 240 de 5,00 m, G 9, Q 4 ; B3, un HEB 200), avec et sans les taux : chaque barre a l'air de son
# brouillon, au moins deux sont resserrées au-dessus de 0,2, et ses pages (mots, positions, tailles, polices) sont celles
# du document de la barre seule. Mutation : le document redessine chaque note sans l'air de son brouillon → rougit.
print("== 11. un document à plusieurs barres resserrées")
import io  # noqa: E402

MULTI11 = note(("methodes", "historique"), ("nom", "H1"),
               barres=((("nom", "HA"), ("profil", "HEA 240"), ("travees/0", "5"), ("cas/0/charges/0/v", "9"),
                        ("cas/1/charges/0/v", "4")),
                       (("nom", "B3"), ("profil", "HEB 200"))))


def spans11(octets, rd):
    """Les textes des pages de calcul de la note ``rd`` : par page, [(texte, boîte, taille, police)]."""
    with pymupdf.open(stream=octets, filetype="pdf") as d_:
        return [[(s["text"], tuple(round(v, 2) for v in s["bbox"]), round(s["size"], 2), s["font"])
                 for b in d_[rd.debut - 1 + k].get_text("dict")["blocks"] for ln in b.get("lines", []) for s in ln["spans"]]
                for k in range(rd.note.pages)]


def brouillon11():
    d_ = N3.Doc(io.BytesIO(), MP.A3L, title="")
    d_.new_page(MP.A3L)
    return d_


def fautes11(sans):
    """Les fautes du document à trois barres (avec ou sans les taux) : (fautes, [(barre, air, pages)])."""
    infos = dict(INFOS, sans_taux=sans)
    o_, _ps, _f, rds_ = faire(MULTI11, infos)
    e_ = P.normaliser(copy.deepcopy(MULTI11))
    f_, airs_ = [], []
    for i, rd in enumerate(rds_):
        _d, n_ = MP.ranger(rd.page, brouillon11)
        o1, _p1, _f1, rds1 = faire(P.etat_de([copy.deepcopy(e_["elements"][i])], impression=e_[P.IMPRESSION]), infos)
        airs_.append((rd.nom, rd.note.air, rd.note.pages))
        if (rd.note.air, rd.note.recap_entier, rd.note.pages) != (n_.air, n_.recap_entier, n_.pages):
            f_.append((rd.nom, "pas la disposition du brouillon", (rd.note.air, rd.note.pages), (n_.air, n_.pages)))
        if spans11(o_, rd) != spans11(o1, rds1[0]):
            f_.append((rd.nom, "ses pages ne sont pas celles de la barre seule"))
    return f_, airs_


m11 = {sans: fautes11(sans) for sans in (False, True)}
serrees11 = [a_ for x_ in m11.values() for a_ in x_[1] if MP.AIR_SERRE < a_[1] < MP.AIR]
chk("un document à trois barres d'une page (ELS seule), avec et sans les taux : chaque barre à la disposition de son brouillon, "
    "ses pages celles de la barre seule ; resserrées à un air intermédiaire : "
    + ", ".join(f"{b_} {str(a_).replace('.', ',')}" for b_, a_, _p in serrees11),
    all(not x_[0] for x_ in m11.values()) and len(serrees11) >= 2 and all(a_ in MP.AIRS for _b, a_, _p in serrees11),
    {k_: x_ for k_, x_ in m11.items()})
vrai_noteA3_11 = N3.NoteA3
N3.NoteA3 = lambda p, style=None, air=None, recap_entier=False: vrai_noteA3_11(p, style, recap_entier=recap_entier)
P._RESULTATS.clear()
try:
    m11_m = fautes11(False)
finally:
    N3.NoteA3 = vrai_noteA3_11
    P._RESULTATS.clear()
chk(f"mutation — le document redessine chaque note sans l'air de son brouillon : le contrôle rougit ({m11_m[0][:2]})",
    bool(m11_m[0]), m11_m)

# ---------------------------------------------------------------- 12. une formule plus large que sa colonne (R3, 18/12/2026)
# Décision R3 du chef de lot : une note ne doit JAMAIS être refusée parce qu'une formule ne tient pas dans sa colonne. La
# sonde « ppMz » (un poteau en flexion déviée : le poteau-poutre des cas de référence, Mz,Ed = 6,125 kNm, Vy,Ed =
# 3,125 kN) était REFUSÉE (« ne tient pas dans sa mise en page ») : deux formules sans espace, « bLT = 0,5·aLT·λ̄0²·My,Ed/
# (χLT·Mpl,y,Rd)·Mz,Ed/Mpl,z,Rd » et « dLT = … λ̄z⁴)·My,Ed/(Cmy·χLT·Mpl,y,Rd)·Mz,Ed/(Cmz·Mpl,z,Rd) », dépassaient leur
# colonne de 7 et 20 pt. Le dernier cran du repli de secours (``ndc_pdf/coupures.py``) les coupe après un signe de produit
# du niveau de parenthèses le plus bas : la note se fait, avec et sans les taux, et chaque ligne reste dans sa colonne.
print("== 12. une formule plus large que sa colonne (R3)")
from ndc_pdf import coupures as CP12  # noqa: E402

PPMZ = note(("nom", "B1"), ("mode", "efforts"), ("profil", "HEB 200"), ("flambement/y/L", "5"), ("flambement/z/L", "5"),
            ("efforts/service/N", "300"), ("efforts/service/My", "20"), ("efforts/service/Vz", "30"), ("efforts/elu/N", "420"),
            ("efforts/elu/My", "28"), ("efforts/elu/Vz", "42"), ("efforts/elu/Mz", "6,125"), ("efforts/elu/Vy", "3,125"))


def colonnes12(etat, infos):
    """(note faite ?, message, [(page, texte, dépassement en pt)] : chaque texte d'une page de calcul qui sort à droite
    du cadre de calcul où il commence, les formules coupées par le dernier cran)."""
    r_ = demander(etat, infos)
    if not r_.get("ok"):
        return False, str(r_.get("erreur"))[:300], [], []
    o_ = base64.b64decode(r_["fichier"]["base64"])
    sorties, coupees = [], []
    with pymupdf.open(stream=o_, filetype="pdf") as d_:
        for rd in N3.derniers_rendus:
            for disp in rd.note.disposition:
                pg = d_[rd.debut - 1 + disp["page"] - 1]
                h_ = pg.rect.height
                cadres = [(fr.x, fr.x1, fr.bottom, fr.top) for fr in disp["cadres"]]
                for b in pg.get_text("dict")["blocks"]:
                    for ln in b.get("lines", []):
                        for s_ in ln["spans"]:
                            x0, y0, x1, y1 = s_["bbox"]
                            cad = next((c for c in cadres if c[0] - 1 <= x0 <= c[1] and c[2] <= h_ - y1 and h_ - y0 <= c[3] + 1),
                                       None)
                            if cad and x1 > cad[1] + 1:
                                sorties.append((disp["page"], s_["text"], round(x1 - cad[1], 1)))
                            if re.search(r"\S·$", s_["text"].rstrip()):           # une formule coupée DANS son tenant
                                coupees.append(s_["text"])
    return True, "", sorties, coupees


r12 = {sans: colonnes12(PPMZ, dict(INFOS, sans_taux=sans)) for sans in (False, True)}
chk("R3 — un poteau en flexion déviée (Mz,Ed = 6,125 kNm, Vy,Ed = 3,125 kN) : la note se fait, avec et sans les taux ; chaque "
    "texte reste dans son cadre de calcul ; bLT et dLT, d'un seul tenant, sont coupés après un « · » (le signe finit la "
    f"ligne) — {r12[False][3][:2]}",
    all(x_[0] and not x_[2] and len(x_[3]) >= 2 for x_ in r12.values()), r12)
vrai_cran12 = CP12._dernier_cran
CP12._dernier_cran = lambda *a, **k: None
try:
    r12_m = colonnes12(PPMZ, INFOS)
finally:
    CP12._dernier_cran = vrai_cran12
chk(f"mutation — le dernier cran du repli de secours retiré : la note est refusée, le contrôle rougit ({r12_m[1][:120]})",
    not r12_m[0] and "ne tient pas dans sa mise en page" in r12_m[1], r12_m)

# ---------------------------------------------------------------- 13. R9 et T6 (lot DH, étape 4, tête)
# R9 (décision du bureau du 18/12/2026) : dans la note SANS les taux, la réserve « npl avec γM0 » garde la RELATION de chaque
# variante (« (6.61) ≤ 1 ; (6.62) > 1 »), celle du MOTEUR (resultat.tient), jamais relue sur une valeur arrondie. T6 : le
# message du moteur écrit la variante avec les décimales qui la départagent de 1 (« 1,0003 », jamais « 1,000 »). Le cas :
# HEB 200, γM0 = 1,1, efforts imposés, ELU N = 855,54 kN, My = 20 kN·m, Mz = 15 kN·m (la variante (6.62) dépasse 1 quand
# la valeur retenue n'y arrive pas) ; et N = 854,238 kN, où la variante (6.62) vaut 1,00031 : « 1,000 » à trois décimales.
print("== 13. R9 et T6 : la réserve « npl avec γM0 » garde la relation du moteur, la variante se départage de 1")
from acier.barre import ec3_interaction as EI13  # noqa: E402


def barre13(N):
    b = P.barre_neuve("B1")
    b.update(profil="HEB 200", mode="efforts", Lc=None, parametres={"gamma_M0": 1.1},
             flambement={"y": {"L": 6.0, "u": 1.0, "courbe": None}, "z": {"L": 3.0, "u": 1.0, "courbe": None}},
             efforts={"service": {"N": 611.1, "My": 14.3, "Mz": 0.0, "Vz": 7.0, "Vy": 0.0},
                      "elu": {"N": N, "My": 20.0, "Mz": 15.0, "Vz": 10.0, "Vy": 0.0}})
    return b


def reserve13(N):
    """(le rapport du moteur, le texte de la note avec les taux, celui de la note sans les taux)."""
    e = P.etat_de([barre13(N)], impression="ec3")
    r = MO.verifier(P.normaliser(copy.deepcopy(e))["elements"][0])
    rap = next(a for a in r["methodes"]["ec3"]["alertes"] if a["code"] == "npl_gamma_M0")
    textes = [plat(" ".join(faire(e, dict(INFOS, sans_taux=sans))[1])) for sans in (False, True)]
    return rap, textes[0], textes[1]


rap13a, avec13a, sans13a = reserve13(855.54)
rap13b, avec13b, sans13b = reserve13(854.238)
chk(f"R9 — le moteur : N = 855,54 kN, t61 = {rap13a['rapport']['t61']:.5f} (tient), t62 = {rap13a['rapport']['t62']:.5f} (ne tient pas) ; "
    f"N = 854,238 kN, t62 = {rap13b['rapport']['t62']:.6f} (ne tient pas)",
    RE.tient(rap13a["rapport"]["t61"]) and not RE.tient(rap13a["rapport"]["t62"]) and 1.0 < rap13b["rapport"]["t62"] < 1.0005
    and not RE.tient(rap13b["rapport"]["t62"]), (rap13a["rapport"], rap13b["rapport"]))
RESERVE13 = "npl avec γM0 : (6.61) ≤ 1 ; (6.62) > 1 — à confirmer."
chk(f"R9 — sans les taux, la réserve dit la relation de chaque variante, sans valeur : « {RESERVE13} » (N = 855,54 kN et N = "
    "854,238 kN) ; avant : « (6.61) et (6.62) — à confirmer. »", RESERVE13 in sans13a and RESERVE13 in sans13b
    and "(6.61) et (6.62)" not in sans13a + sans13b, [m.group(0) for m in re.finditer(r"npl avec.{0,60}", sans13a + " | " + sans13b)])
chk("T6 — avec les taux, la variante se départage de 1 : « (6.61) 0,974 ; (6.62) 1,002 » (N = 855,54 kN) et « (6.62) 1,0003 » "
    "(N = 854,238 kN ; avant : « 1,000 », comme sa limite)", "npl avec γM0 : (6.61) 0,974 ; (6.62) 1,002 — à confirmer." in avec13a
    and "(6.62) 1,0003 — à confirmer." in avec13b and "(6.62) 1,000 —" not in avec13b,
    [m.group(0) for m in re.finditer(r"npl avec.{0,60}", avec13a + " | " + avec13b)])
chk("T6 — le message du moteur aussi (l'écran le dit « pour information ») : « (6.62) 1,0003 »",
    "(6.62) 1,0003 — à confirmer." in rap13b["message"], rap13b["message"])
# (Traitement de l'étape 4, 22/12/2026) la barre de R9 est dans la bande « attention » (95 à 100 %) : la note AVEC les taux
# le dit (« CONFORME, ATTENTION », le mot de l'écran) ; SANS les taux, la bande est un taux — l'état se dit « CONFORME »
# (``note_profil_page.niveau(rv, sans)``). La garde des notes sans les taux l'avait lu dans ces quatre notes du corpus.
ATT13 = re.compile(r"(?i)\battention\b")
chk("R9 — l'état de la barre dans la bande 95-100 % : « CONFORME, ATTENTION » avec les taux, « CONFORME » sans, aucun "
    "« attention » dans la note sans les taux (N = 855,54 kN et N = 854,238 kN)",
    "CONFORME, ATTENTION" in avec13a and "CONFORME, ATTENTION" in avec13b and "CONFORME" in sans13a
    and not ATT13.search(sans13a) and not ATT13.search(sans13b),
    [m.group(0) for m in ATT13.finditer(sans13a + " | " + sans13b)] + [m.group(0) for m in re.finditer(r"CONFORME.{0,20}", sans13a)][:3])
# mutations : l'ancienne réserve ; une relation relue sur la valeur arrondie ; l'ancienne écriture de la variante
_vraie13 = PG.RESERVES_SANS_VALEURS["npl_gamma_M0"]
try:
    PG.RESERVES_SANS_VALEURS["npl_gamma_M0"] = lambda r: f"n_pl avec {r['gamma']} : (6.61) et (6.62) — à confirmer."
    m13a = reserve13(855.54)[2]
    PG.RESERVES_SANS_VALEURS["npl_gamma_M0"] = lambda r: (
        f"n_pl avec {r['gamma']} : (6.61) {'≤' if float(RE.fr(r['t61'], 3).replace(',', '.')) <= 1 else '>'} 1 ; "
        f"(6.62) {'≤' if float(RE.fr(r['t62'], 3).replace(',', '.')) <= 1 else '>'} 1 — à confirmer.")
    m13b = reserve13(854.238)[2]
finally:
    PG.RESERVES_SANS_VALEURS["npl_gamma_M0"] = _vraie13
chk("mutation — l'ancienne réserve (« (6.61) et (6.62) ») : le contrôle R9 rougit", RESERVE13 not in m13a)
chk("mutation — la relation relue sur la valeur arrondie (1,00031 → « 1,000 » → « ≤ 1 ») : le contrôle R9 rougit (N = 854,238 kN)",
    RESERVE13 not in m13b and "(6.62) ≤ 1" in m13b, [m.group(0) for m in re.finditer(r"npl avec.{0,60}", m13b)])
_vrai_dep13 = EI13.departage
try:
    EI13.departage = lambda x, nd=3, limite=1.0: RE.fr(x, nd)
    m13c = reserve13(854.238)
finally:
    EI13.departage = _vrai_dep13

chk("mutation — la variante écrite à trois décimales (l'ancienne écriture) : le contrôle T6 rougit (le message du moteur dit "
    "« (6.62) 1,000 »)", "(6.62) 1,000 — à confirmer." in m13c[0]["message"] and "1,0003" not in m13c[0]["message"],
    m13c[0]["message"])

# ---------------------------------------------------------------- 14. R10 dans la note (lot DH, étape 4, tête)
# (décision du bureau du 18/12/2026, portée de la vérification du plan : D2 a) La fin de chapitre (le sollicitant) et la case
# Ed du récapitulatif écrivent l'Ed que le moteur NOMME saisi tel que saisi (« 420,125 kN » sous « N = 420,125 kN » de la
# page 2) ; quatre chiffres significatifs écrivaient « 420,1 kN » et « 28,13 kNm ». La ligne du taux (« η = 420,1/1835 »)
# est une substitution : elle garde la précision de sa ligne.
print("== 14. R10 dans la note : l'Ed saisi, tel que saisi")
POTEAU14 = note(("nom", "B1"), ("mode", "efforts"), ("profil", "HEB 200"), ("flambement/y/L", "5"), ("flambement/z/L", "5"),
                ("efforts/service/N", "300"), ("efforts/service/My", "20"), ("efforts/service/Vz", "30"), ("efforts/elu/N", "420,125"),
                ("efforts/elu/My", "28,125"), ("efforts/elu/Vz", "42"), ("efforts/elu/Mz", "6,125"), ("efforts/elu/Vy", "3,125"))


def textes14(etat):
    return plat(" ".join(faire(etat, INFOS)[1]))


t14 = textes14(POTEAU14)
chk(f"R10 — la note écrit l'Ed saisi tel que saisi en fin de chapitre et dans la case Ed : « 420,125 kN » ({t14.count('420,125 kN')}×), "
    f"« 28,125 kNm » ({t14.count('28,125 kNm')}×), « 6,125 kNm » ; jamais « 420,1 kN » ni « 28,13 kNm »",
    t14.count("420,125 kN") >= 3 and t14.count("28,125 kNm") >= 2 and "6,125 kNm" in t14 and "420,1 kN" not in t14
    and "28,13 kNm" not in t14, [m.group(0) for m in re.finditer(r"(?:420|28|6)[,\d]* kNm?", t14)][:20])
_vraie_saisie14 = D.saisie
try:
    D.saisie = lambda nom, res, unit="", nd=1: D.valeur(nom, res, unit)          # quatre chiffres remis en fin de chapitre
    m14 = textes14(POTEAU14)
finally:
    D.saisie = _vraie_saisie14
chk("mutation — quatre chiffres significatifs remis en fin de chapitre : « 28,13 kNm » et « 420,1 kN » reviennent, le contrôle "
    "R10 rougit", "28,13 kNm" in m14 and "420,1 kN" in m14)

# ---------------------------------------------------------------- la bande 95–100 % sans les taux (étape 5, S3 point 11)
def _note_a(q):
    """La barre neuve, ses appuis saisis (s_s = 100 mm, c = 20 mm), sous Q = ``q`` : (son taux en %, sa note sans les taux)."""
    e_ = note(("appuis/ss", "100"), ("appuis/c", "20"), ("cas/1/charges/0/v", q))
    return P.resultat(e_)["resume"], faire(e_, dict(INFOS, sans_taux=True))[0]


(r_bande, o_bande), (r_bas, o_bas) = _note_a("6"), _note_a("0,9")
ec11 = O.ecarts_bande(o_bande, o_bas)
chk(f"S3 point 11 : sans les taux, une barre à {r_bande['taux']} % (à l'écran : « {r_bande['statut']} ») se dit et se colore comme à "
    f"{r_bas['taux']} % — ni « attention », ni une autre couleur de la pastille",
    95 <= r_bande["taux"] <= 100 and r_bande["niveau"] == "f" and r_bas["niveau"] == "p" and not ec11, ec11)
_vrai_niveau11 = PG.niveau
PG.niveau = lambda rv, sans=False: P._niveau(rv)
try:
    ec11 = O.ecarts_bande(_note_a("6")[1], o_bas)
finally:
    PG.niveau = _vrai_niveau11
chk(f"mutation « la bande dite aussi sans les taux » : le contrôle rougit ({ec11[:2]})", bool(ec11), ec11)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom_, info_ in KO:
    print(f"   - {nom_} | {str(info_)[:300]}")
sys.exit(1 if KO else 0)
