# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Charges sur plancher » sur le site (api_web/plancher.telecharger → api_web/note_cas.py → le générateur A3,
``plancher/charges/note.generer_document``), vérifiée en Python ordinaire.

- ce que les trois notes faites de cas ont en commun (``note_cas_outils.controles``) : un PDF A3 — la garde, le récapitulatif à
  plusieurs cas, les pages de chacun —, l'identification, le routeur et ses refus, les mutations, le navigateur ;
- PARITÉ avec l'écran du site, cas par cas : le calcul que la note refait (``Calcul`` : ``etat.construire`` puis
  ``verification.verifier``) rend le statut, le taux, la vérification gouvernante et chaque ligne de vérification (effet E,
  résistance R, taux, statut) du moteur de l'écran (``plancher._calculer``) ; le verdict, le taux de chaque famille, les efforts et
  les résistances de chaque élément, les charges saisies (engins et leurs appuis, étançons, files d'étais, stocks) et les appuis
  de l'écran s'écrivent dans les pages du cas. Seul écart de VERDICT, mesuré et rapporté : entre 85 et 95 %, l'écran dit
  « Conforme » (le code couleur du bureau), la note « CONFORME · ATTENTION » (le seuil du moteur,
  ``parametres.seuil_attention`` = 0,85) ;
- un cas que le moteur ne sait pas construire arrête la note avec le message de l'écran (« Donnée manquante : … ») ; un cas
  « données manquantes » (refus du moteur, P-7) se fait.

    python3 tests/test_note_plancher.py
"""
import copy
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

import note_cas_outils as O  # noqa: E402
from plancher.charges import ecriture as EC  # noqa: E402
from acier.note_a3 import composer as CO  # noqa: E402
from acier.note_a3.developpement import unites  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import plancher as PL  # noqa: E402
from plancher.charges import note as NT  # noqa: E402
from plancher.charges import note_a3_textes as TX  # noqa: E402
from plancher.charges.parametres import DEFAUT as PAS  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def note_de(*cas_):
    """Une note faite des cas donnés (chacun pris d'une note d'exemple, construite par les saisies de l'écran)."""
    e = copy.deepcopy(cas_[0])
    for x in cas_[1:]:
        e["cas"] += copy.deepcopy(x["cas"])
        for k in ("engins", "repartiteurs", "hourdis"):
            e["fiches"][k] += [f for f in x["fiches"][k] if f not in e["fiches"][k]]
    return PL.normaliser(e)


H, D, P = PL.exemple("hourdis"), PL.exemple("dalle"), PL.exemple("predalle")
NOK = copy.deepcopy(H)
PL._faire(NOK, (["nom"], "C4 sans répartiteur"), (["appuis", 4, "repartiteur"], "aucun"), (["filieres", 0, "-"], "1"))
ETATS = {
    "hourdis (engin sur plateaux, étançon sur filière, stock)": PL.normaliser(H),
    "trois cas : hourdis, dalle coulée, hourdis NON CONFORME": note_de(H, D, NOK),
    "prédalle sans chape durcie (données manquantes, P-7), puis dalle": note_de(P, D),
    "neuve (le SP 200-4X du catalogue Ergon par défaut)": PL.normaliser(PL.nouvel_etat()),
    "fiche générique à renseigner (données manquantes)": PL.normaliser(PL._faire(
        PL.nouvel_etat(), (["plancher", "hourdis", "type_cat"], "Hourdis générique 200 · à renseigner"))),
    # (24/12/2026, l'état SUIT : avec le M_cr de l'exemple, 60 kN·m, H2, H3 et H7 sont en zone fissurée, « à vérifier » ; à 100, aucun ne l'est. Le
    #  poids des tôles porte le tranchant de 90,5 à 91,1 %)
    "hourdis, V_Rd = 95 kN et M_cr = 100 kN·m (tranchant à 91,1 %)": PL.normaliser(PL._faire(
        copy.deepcopy(H), (["plancher", "hourdis", "V_Rd"], "95"), (["plancher", "hourdis", "M_cr"], "100"))),
}
INFOS = {"nom": "Levage", "chantier": "Quai 4", "indice": "B", "date": "01/02/2026"}
STATUT_NOTE_ECRAN = {"ok": "p", "attention": "f", "nok": "r"}
MULTI = "trois cas : hourdis, dalle coulée, hourdis NON CONFORME"

# 1. ce que les trois notes faites de cas ont en commun
NOTES, DEBUTS = O.controles(chk, PL, ETATS, MULTI, INFOS, lambda e, c: NT.Calcul(e, c).titre())
statuts_essai = sorted({(PL._calculer(e, c).get("res") or {}).get("statut") for e in ETATS.values() for c in e["cas"]})
chk(f"les états d'essai couvrent les statuts du moteur : {statuts_essai}", {"attention", "nok", "refus"} <= set(statuts_essai), statuts_essai)

# 2. la parité avec l'écran du site
taux = lambda t: CO.taux(t, t <= 1.0)  # noqa: E731
ecarts, verdicts, n_cas, n_v, n_ch = [], [], 0, 0, 0
for nom, e in ETATS.items():
    tx = O.pages(NOTES[nom], brut=True)
    for i, c in enumerate(e["cas"]):
        n_cas += 1
        ei = copy.deepcopy(e)
        ei["actif"] = i
        r = PL.resultat(ei)
        site, calc = PL._calculer(ei, ei["cas"][i])["res"], NT.Calcul(ei, ei["cas"][i])
        cle = lambda x: (x["statut"], x.get("taux_max"), x.get("gouverne"),  # noqa: E731
                         [(v["famille"], v["objet"], v.get("E"), v.get("R"), v["taux"], v["statut"]) for v in x.get("verifications", [])])
        if cle(site) != cle(calc.res):
            ecarts.append((nom, i, "calcul", cle(site)[:3], cle(calc.res)[:3]))
        d0, n = DEBUTS[nom][i]
        p = O.norm(" ".join(tx[d0:d0 + n]))
        mot = TX.libelle_statut(site)
        if mot[0] not in p:
            ecarts.append((nom, i, "statut", mot[0]))
        # ce que l'écran dit du cas, sur une note qui n'a que lui : l'en-tête quand il est écrit, sinon le mot de la tête
        seul = PL.resultat(dict(ei, cas=[ei["cas"][i]], actif=0))
        statut_ecran = (re.search(r'class="status (\w+)"', seul["statut_html"]) or re.search(r'<span class="vd (\w)"', seul["resultat"])).group(1)
        v = O.verdict(r["resultat"])
        if site["statut"] == "refus":
            if v != ("c", "—") or "Vérification impossible" not in r["resultat"] or statut_ecran != "c":
                ecarts.append((nom, i, "refus", v, statut_ecran))
            continue
        t, g = site["taux_max"], site["gouverne"]
        if v is None or v[1] != f"{C.pct(t)} %" or f"η max {taux(t)}" not in p or calc.gouvernant() not in p:
            ecarts.append((nom, i, "η", v, taux(t), calc.gouvernant()))
        if statut_ecran != ("v" if mot == TX.A_VERIFIER else STATUT_NOTE_ECRAN[site["statut"]]):
            verdicts.append((nom, c["nom"], t, statut_ecran, mot[0]))
        # le taux de chaque famille (colonne Résultat) : sa pire ligne, au récapitulatif de la note
        pires = {}
        for x in site["verifications"]:
            if x["taux"] is not None and x["statut"] in ("ok", "attention", "nok"):
                pires[x["famille"]] = max(pires.get(x["famille"], 0.0), x["taux"])
        ecrits = {PL.PF.LIB_FAM[f]: t_ for f, t_ in pires.items()}
        for nom_l, piece, niv, txt in O.lignes_resultat(r["resultat"]):
            if nom_l in ecrits and re.fullmatch(r"\d+ %", txt):
                n_v += 1
                if txt != f"{C.pct(ecrits[nom_l])} %" or not O.present(taux(ecrits[nom_l]), p):
                    ecarts.append((nom, i, "famille", nom_l, txt, ecrits[nom_l]))
            m = re.fullmatch(r"(\w+) · (\d+(?:,\d+)?) kN", nom_l)
            if m:   # un appui de l'écran (« P1 · 45 kN », établi compact : l'élément qui le porte est sur la ligne du dessous)
                n_ch += 1
                if not re.search(rf"\b{m.group(1)} .*? {m.group(2)} ", p):
                    ecarts.append((nom, i, "appui", nom_l))
        # moment, tranchant, résistances et taux de chaque élément : les lignes du moteur
        for x in site["elements"]:
            n_v += 2
            adm = EC.saisie if x.get("adm_saisie") else EC.resultat
            ligne = " ".join((EC.resultat(x["M_max"], 1), adm(x["M_adm"], 1), taux(x["taux_M"]), EC.resultat(x["V_max"], 1), adm(x["V_adm"], 1), taux(x["taux_V"])))
            if O.norm(ligne) not in p:
                ecarts.append((nom, i, "élément", x["nom"], ligne))
        # les charges saisies (cadre Données) = une ligne du chapitre « Charges »
        for ch in ei["cas"][i]["charges"]:
            n_ch += 1
            P = ch.get("P") or 0
            attendu = ([EC.saisie(v_) for v_ in P.values()] if isinstance(P, dict) else ["étançon", EC.saisie(P)] if ch["type"] == "ponctuel"
                       else [f"file d'étais, {EC.saisie(ch.get('p') or 0, 1)} kN/m"] if ch["type"] == "lineaire" else [f"stock, {EC.saisie(ch.get('q') or 0, 1)} kN/m²"])
            if ch["ref"] not in p or not all(O.norm(unites(a)) in p for a in attendu):
                ecarts.append((nom, i, "charge", ch["ref"], attendu))
chk(f"parité : {n_cas} cas, {n_v} taux et lignes d'éléments, {n_ch} charges et appuis — la note écrit le statut, le taux, la vérification "
    "gouvernante, les taux des familles, les efforts et les résistances de chaque élément et les charges de l'écran",
    not ecarts and n_cas >= 9 and n_v >= 60 and n_ch >= 15, ecarts[:6])
chk("le seul écart de verdict mesuré : entre 85 et 95 %, l'écran dit « Conforme » (code du bureau), la note « CONFORME · ATTENTION » "
    "(seuil du moteur, 0,85)", len(verdicts) >= 1 and all(PAS.seuil_attention < x[2] < 0.95 and x[3] == "p" and x[4] == "CONFORME · ATTENTION" for x in verdicts),
    verdicts)
for x in verdicts:
    print(f"--   écart de verdict rapporté : {x[1]} à {x[2] * 100:.2f} % — écran « Conforme », note « {x[4]} »")

# 3. un cas que le moteur ne sait pas construire : la note s'arrête avec le message de l'écran
vrai_c = PL.ET.construire


def construire(etat, cas):
    if cas["nom"].startswith("C2"):
        raise KeyError("fiche de plateau « Tôle 9 » absente")
    return vrai_c(etat, cas)


e = ETATS[MULTI]
with O.mutant(PL.ET, "construire", construire):
    r, _o = O.note_du_site(PL, e, INFOS)
    ecran = O.ecran(PL.resultat(dict(copy.deepcopy(e), actif=1))["resultat"])
chk("un cas que le moteur ne construit pas arrête la note, avec le message que l'écran montre (« Donnée manquante : … »)",
    not r["ok"] and "Cas « C2 dalle »" in r["erreur"] and "Donnée manquante" in r["erreur"] and "Tôle 9" in r["erreur"]
    and "Tôle 9" in ecran, (r.get("erreur"), ecran[:200]))

# 4. l'écran ne montre plus de champ d'identification : il dit d'où vient celle de la note
donnees = PL.resultat(copy.deepcopy(e))["donnees"]
chk("l'écran ne montre plus de champ d'identification (un seul composant, les trois formats) : il dit d'où vient celle "
    "de la note PDF", 'data-chemin="identification/' not in donnees and f'title="{C.esc(PL.PS.AIDE_IDENTIFICATION)}"' in donnees,      # (au survol de ⓘ)
    donnees.count("identification/"))

# 5. (lot DH, étape 4, reliquat 50 — décision du bureau du 19/12/2026) la donnée ABSENTE d'une fiche de la bibliothèque s'écrit d'UNE
# façon, « à renseigner », sans unité. (01/01/2027, la suite SUIT) la résistance d'une filière est celle du CALCUL : la filière F1, un
# HEB 140 S235, dont la note disait « f à renseigner », a f = 235 MPa — la limite d'élasticité de sa nuance à son épaisseur
def brut(nom) -> str:
    return " ".join(O.norm(t) for t in O.pages(NOTES[nom], brut=True))


H1, GEN = "hourdis (engin sur plateaux, étançon sur filière, stock)", "fiche générique à renseigner (données manquantes)"
VIDE = re.compile(r"(?<![\w)])—\s*(?:MPa|N/mm²|kN|mm|m)\b|source : —|\b[fE] = —")
fy = NT.Calcul(ETATS[H1], ETATS[H1]["cas"][0]).index["filieres"]["F1"].fy
chk(f"reliquat 50 · la filière du catalogue : la résistance de son calcul ({fy} N/mm²), sa masse à une décimale ; aucune unité sans sa valeur",
    fy == 235 and "f = 235 N/mm², E = 210 000 N/mm², 33,7 kg/m" in brut(H1) and "33,722" not in brut(H1) and not VIDE.search(brut(H1) + brut(GEN)),
    [m.group(0) for m in VIDE.finditer(brut(H1) + brut(GEN))][:4])
chk("reliquat 50 · une donnée absente ou illisible (None, « — », « », nan) → « à renseigner », sans unité ; un nombre écrit en texte "
    "(« 235 ») relu comme un nombre ; une source absente → « à renseigner »",
    [TX._resistance(x) for x in (None, "—", "", float("nan"), 235, "235")] == ["f à renseigner"] * 4 + [f"f = {EC.saisie(235)} MPa"] * 2
    and TX._source(None) == TX._source("") == TX._source("  ") == TX.A_RENSEIGNER == "à renseigner",
    ([TX._resistance(x) for x in (None, "—", "", float("nan"), 235, "235")], TX._source(None), TX._source("")))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
