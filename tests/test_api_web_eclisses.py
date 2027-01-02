# -*- coding: utf-8 -*-
"""Le JOINT PAR ÉCLISSES du module « Assemblages métalliques » du site (api_web/assemblages_continuite.py) : la
huitième configuration, du site seul. Ce que le site affiche est ce que le moteur calcule ; chaque contrôle rougit si
l'on retire ce qu'il protège (partie 10 : les mutations).

  1. La configuration : au registre du SITE (pas au catalogue Streamlit), au menu Configuration, à sa place dans
     l'ordre ; une note neuve calcule, 50 % (le joint de la note du bureau et sa combinaison de soulèvement).
  2. Le cadre Données : chaque champ que le moteur déclare visible (entrees.champ_visible) est dans le cadre, et
     seulement lui, dans dix états (semelles différentes, intérieur, quatre files, catégories, service, profilé et
     acier personnalisés) ; les sept rubriques ; les cartes des combinaisons.
  3. La saisie : combinaisons (ajouter, écrire, renommer, retirer jusqu'à la dernière, douze au plus, refus), nombres
     de rangées et de colonnes bornés comme le moteur les borne (COMPTES_MAXI lié à entrees.ENTIERS), refus.
  4. Le résultat = le moteur : une ligne par pièce, une ligne par combinaison, la résistance du joint, la
     géométrie ; les fenêtres de calcul (substitutions, combinaison qui gouverne, tableau signé des efforts par boulon
     d'âme, paramètres retenus, ce que la vérification ne couvre pas).
  5. Les dessins : quatre vues (cinq quand les semelles diffèrent) ; chaque cote, pièce ou poignée cliquable mène à
     un champ du cadre ou à un sélecteur qui existe (R1 : un raccourci, jamais le seul accès) ; la poignée « + » se
     tait à huit rangées ; la vue Efforts suit la combinaison choisie ; l'en-tête des vues.
  6. Le prédimensionnement à l'écran : le bloc et le sélecteur des solutions, « Appliquer » ; le bloc « À corriger »
     (une pince trop courte et sa retouche, qui lève le défaut) ; sans solution : la POUTRE nommée, « Profilés qui
     conviennent » ; aucun boulon ne loge.
  7. Les exemples à charger : la note du bureau, les trois exemples publiés.
  8. Le changement de configuration : ce qui est gardé (cartouche, classe des boulons), l'état d'écran du joint.
  9. La note PDF : son générateur est celui du paquet du joint ; trois pages et plus, sans débordement, sur une
     batterie de cas ; les formules obligatoires toutes imprimées ; la note sans les taux ; la note du site.
 10. Mutations.
 11. Chaque DONNÉE du cadre change le dessin, le résultat, les propositions ou la note : aucun champ mort (joué une
     fois, hors des mutations de l'écran : ≈ 15 s).

    /usr/bin/python3.12 tests/test_api_web_eclisses.py        (pdftotext et pymupdf requis pour 9)
"""
import base64
import copy
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import types

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import mutations as MU  # noqa: E402
import pymupdf  # noqa: E402

from acier import registre as RG  # noqa: E402
from acier.assemblages.note_kit import SANS_TAUX  # noqa: E402
from acier.assemblages.poutre_poutre.eclisses import (entrees as E, moteur as M, note as NO,  # noqa: E402
                                                      predim as PR, synthese as Y, verifs as VE)
from bancs_assemblages import eclisses as B  # noqa: E402
from acier.assemblages.poutre_poutre.eclisses import note_a3 as N3  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import note as NP  # noqa: E402
from acier.bibliotheques import PERSO  # noqa: E402
from api_web import assemblages as A  # noqa: E402
from api_web import assemblages_continuite as AC  # noqa: E402
from api_web import assemblages_corriger as CR  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import note_assemblages as NA  # noqa: E402

CLE = "eclisses"
CFG = A.CONFIGS[CLE]
from acier.assemblages.poutre_poutre.eclisses import formules as FEC_M  # noqa: E402
MUTABLES = {"continuite": AC, "carte": A, "corriger": CR, "note": NO, "note_a3": N3, "formules": FEC_M, "commun": C}
# (29/12/2026) les modules à REJOUER quand un autre est muté : le type A3 du joint (``note_a3.TYPE``) tient la classe
# ``Note`` et ``segments_hypotheses`` de sa note PAR RÉFÉRENCE — muter ``note`` sans rejouer ``note_a3`` laisserait la
# note A3 lire la classe d'origine, et la mutation ne prouverait rien
REJOUES = {"note": (N3,), "note_a3": ()}
# … et ceux qui se rejouent DANS leur propre espace de noms : le générateur de ``note_a3`` écrit ce qu'il a imprimé dans
# une mémoire de son module (``dernier_rendu``) que les contrôles relisent — rejoué à côté, il l'écrirait ailleurs
EN_PLACE = {"note_a3"}
# les quatorze mots des formules de ce joint que la règle des indices écrivait comme des symboles (24/12/2026) ; les symboles de ce
# joint dont l'indice est un mot
MOTS = frozenset({"about", "axe", "bloc", "brute", "droit", "jusqu", "long", "nette", "part", "pire", "rive", "rives", "seule", "trous"})
SYMBOLES = {"fub", "tfo", "zsup", "zinf", "nrive", "ntrous", "xmax", "ymax", "Ant", "Anv", "Anet", "Inet", "Wnet", "Lcr"}


def net(h):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h or ""))).strip()


def neuf(**chg):
    """Une note d'un joint neuf ; ``chg`` : {chemin: valeur} appliqués par ``A.modifier`` (tous acceptés)."""
    etat = A.normaliser({"version": 1, "assemblages": [A.nouvel_assemblage(CLE)], "actif": 0})
    for k, v in chg.items():
        m = A.modifier(etat, k.split("/"), v)
        if m:
            raise AssertionError(f"{k} = {v!r} refusé : {m}")
    return etat


def u_de(etat):
    return etat["assemblages"][etat["actif"]]["values"]


def R_de(etat):
    return A._bilan(CFG, etat["assemblages"][etat["actif"]])["R"]


def cas(N=0.0, V=88.0, Md=22.88, nom="ELU"):
    return [{"nom": nom, "N": N, "V": V, "M": Md}]


def avec_combi(N, V, Md):
    """Une note d'un joint neuf sous UNE combinaison (N, V, M)."""
    etat = neuf()
    A.modifier(etat, ["v", "combis", 1, "-"], 1)
    for k, x in (("N", N), ("V", V), ("M", Md)):
        A.modifier(etat, ["v", "combis", 0, k], str(x).replace(".", ","))
    return etat


def mots_abimes(ouverte=False):
    """Les mots français que les fenêtres de calcul écrivent comme des symboles (« r » indice « ive ») : le joint neuf ; un HEB 500 en
    traction, des plats dehors et dedans, fourrure, sept rangées d'âme, service vérifié ; quatre files. ``ouverte`` : sous la règle
    d'AVANT le jeu fermé (``commun._est_symbole`` — tout mot court en minuscules y était un symbole, sauf ceux d'une liste) : ce que
    le jeu fermé garde, et la preuve que ce contrôle voit ces mots."""
    garde, out = C._est_symbole, set()
    if ouverte:
        C._est_symbole = lambda base, reste, autres=(): garde(base, reste, autres) or (reste.isalpha() and reste.islower() and len(base + reste) <= 5)
    try:
        for chg in ({}, {"v/profil_P": "HEB 500", "v/boulon_u": "M12", "v/dis_s": E.DEUX, "v/bpi_s": "110", "v/els": "Oui", "v/t_fo": "6", "v/hp_w": "390",
                         "v/nr_w": "7", "v/p1_w": "58", "v/combis/0/N": "300"},
                    {"v/dis_s": E.DEUX, "v/bpi_s": "110", "v/boulon_u": "M16", "v/nf_s": "4", "v/w_s": "95", "v/p2_s": "50", "v/combis/0/N": "300"}):
            v = A.resultat(neuf(**chg))["volets"]
            out |= {b_ + s_ for b_, s_ in re.findall(r"([A-Za-zÀ-ÿ])<sub>([a-zà-ÿ]{2,})</sub>", v)}
    finally:
        C._est_symbole = garde
    return out - SYMBOLES


def gestes(svg, attribut):
    """Les gestes ``attribut`` (« data-plan-cote », « data-plan-clic ») d'un dessin : leurs dictionnaires {chemin, valeur…}."""
    return [json.loads(html.unescape(x)) for x in re.findall(attribut + r'="([^"]+)"', svg)]


def texte_pdf(octets):
    """Le texte de chaque page d'un PDF (pdftotext), dans l'ordre."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(octets)
    try:
        t = subprocess.run(["pdftotext", "-layout", f.name, "-"], capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(f.name)
    pages = t.split("\f")
    return pages[:-1] if pages and not pages[-1].strip() else pages


def texte_a3(octets):
    """Le texte de chaque page d'une note A3, dans l'ordre de lecture de ses blocs (pymupdf) : ses pages ont plusieurs
    colonnes, que ``pdftotext -layout`` entrelace ligne à ligne (une phrase de la conclusion y sort coupée par la
    colonne voisine)."""
    with pymupdf.open(stream=octets, filetype="pdf") as d:
        return [p.get_text() for p in d]


def controles():
    out = MU.releve()

    def c(nom, cond, info=""):
        out.append((nom, bool(cond), info))

    # ============================================================== 1. la configuration
    fam = {f.id: [a.id for a in f.assemblages] for f in RG.familles_site()}
    cat = [a.id for f in RG.FAMILLES for a in f.assemblages]
    c("1 · le joint par éclisses est au registre du SITE, dans la famille poutre–poutre, après ses trois attaches — et PAS au catalogue Streamlit",
      fam["poutre_poutre"][-1] == CLE and CLE not in cat and len(cat) == 7 and RG.trouver(CLE)[1].etat == "site"
      and not RG.trouver(CLE)[1].disponible, (fam, cat))
    c("1 · huit configurations sur le site, dans l'ordre du registre ; le joint en quatrième", A.ordre().index(CLE) == 3 and len(A.ordre()) == 8, A.ordre())
    etat = neuf()
    r = A.resultat(etat)
    menu = re.search(r'<select data-chemin="type"[^>]*>(.*?)</select>', r["donnees"], re.S).group(1)
    c("1 · le menu Configuration le nomme « Poutre – Poutre · Éclisses », sélectionné",
      re.search(r'<option value="eclisses" selected>Poutre – Poutre · Éclisses</option>', menu) is not None and menu.count("<option") == 8, net(menu))
    R = R_de(etat)
    c("1 · une note neuve calcule : conforme, 50 %, dimensionnée par la pression diamétrale dans l'âme (le joint de la note du bureau)",
      # (25/12/2026, lot 3 — la suite SUIT : le mot d'un assemblage seul se lit dans la tête des résultats, plus dans leur en-tête)
      re.search(r'<span class="vd p"[^>]*><i>.*?</i>Conforme</span>', r["resultat"], re.S) is not None and r["statut_html"] == "" and r["resume"]["taux"] == 50 and r["resume"]["niveau"] == "p"
      and r["resume"]["gouvernant"] == "A1 · Éclisses · Boulons d'âme · Pression diamétrale – âme" and R.verified and abs(R.eta_max - 0.503) < 1e-3, r["resume"])
    c("1 · la ligne de la liste du projet : « HEA 280 éclissé · 2 combinaisons »", "Éclisses · HEA 280 éclissé · 2 combinaisons" in net(r["resultat"]))

    # ============================================================== 2. le cadre Données
    etats = {"défaut": {}, "semelles différentes": {"v/sym": False}, "intérieur": {"v/dis_s": E.INT}, "extérieur + intérieur, 4 files": {"v/dis_s": E.DEUX, "v/nf_s": "4"},
             "inférieure à 4 files": {"v/sym": False, "v/nf_i": "4", "v/dis_i": E.INT}, "catégorie B": {"v/cat": "B"}, "catégorie C": {"v/cat": "C"},
             "service": {"v/els": True}, "profilé personnalisé": {"v/profil_P": PERSO}, "acier personnalisé": {"v/nuance_w": PERSO}}
    ecarts = {}
    for nom, chg in etats.items():
        e = neuf(**chg)
        vus = set(re.findall(r'data-chemin="v/([A-Za-z0-9_]+)"', A.resultat(e)["donnees"]))
        attendus = {k for k in E.CHAMPS if E.champ_visible(u_de(e), k) and k != "id_rep"}
        if vus - {"combis"} != attendus:
            ecarts[nom] = (sorted(attendus - vus), sorted(vus - attendus))
    c(f"2 · dans {len(etats)} états, le cadre porte chaque champ que le moteur déclare visible, et seulement lui", not ecarts, ecarts)
    d = A.resultat(neuf())["donnees"]
    titres = re.findall(r'<span class="tt">(.*?)</span>', d)
    c("2 · sept rubriques : Assemblage · Poutres · Couvre-joints de semelle · Éclisses d'âme · Boulons · Efforts ELU · Options",
      [html.unescape(t) for t in titres] == ["Assemblage", "Poutres", "Couvre-joints de semelle", "Éclisses d'âme", "Boulons", "Efforts ELU", "Options"], titres)
    c("2 · le domaine d'emploi est écrit dans la première rubrique (même profilé, même axe ; pas un faîtage)",
      "Deux poutres du MÊME profilé" in net(d) and "faîtage" in net(d))
    c("2 · deux cartes de combinaison (nom, N, V, M, retirer), « Ajouter une combinaison », et le choix des efforts dessinés",
      d.count('class="secard asm-combi"') == 2 and all(f'data-chemin="v/combis/{i}/{k}"' in d for i in (0, 1) for k in ("nom", "N", "V", "M", "-"))
      and 'data-chemin="v/combis/+"' in d and 'data-chemin="cas_vu"' in d)
    seule = neuf()
    A.modifier(seule, ["v", "combis", 1, "-"], 1)
    d1 = A.resultat(seule)["donnees"]
    c("2 · une seule combinaison : pas de bouton « retirer », pas de choix des efforts dessinés",
      d1.count('class="secard asm-combi"') == 1 and 'data-chemin="v/combis/0/-"' not in d1 and 'data-chemin="cas_vu"' not in d1)
    asym = A.resultat(neuf(**{"v/sym": False}))["donnees"]
    c("2 · semelles différentes : deux groupes « Semelle supérieure » et « Semelle inférieure » ; identiques : « Les deux semelles »",
      "Semelle supérieure" in asym and "Semelle inférieure" in asym and "Les deux semelles" in d and "Semelle inférieure" not in net(d).replace("Semelle inférieure identique", ""))

    # ============================================================== 3. la saisie
    e = neuf()
    refus = [A.modifier(e, ["v", "combis", "+"], 1)]
    for k, x in (("nom", "ELU 3 · vent"), ("N", "-40"), ("V", "20"), ("M", "-55,5")):
        refus.append(A.modifier(e, ["v", "combis", 2, k], x))
    c("3 · une combinaison ajoutée (« ELU 3 »), renommée et saisie : N, V et M signés, virgule décimale",
      not any(refus) and u_de(e)["combis"][2] == {"nom": "ELU 3 · vent", "N": -40.0, "V": 20.0, "M": -55.5}, (refus, u_de(e)["combis"]))
    avant = [dict(x) for x in u_de(e)["combis"]]
    msgs = [A.modifier(e, ["v", "combis", 2, "M"], "abc"), A.modifier(e, ["v", "combis", 9, "M"], "1"), A.modifier(e, ["v", "combis", 0, "Q"], "1"),
            A.modifier(e, ["v", "combis", 0, "N"], "")]
    c("3 · refus : nombre illisible, combinaison inconnue, champ inconnu, valeur vide — la table reste intacte",
      all(msgs) and u_de(e)["combis"] == avant and "illisible" in msgs[0] and "inconnue" in msgs[1], msgs)
    A.modifier(e, ["v", "combis", 0, "-"], 1)
    A.modifier(e, ["v", "combis", 0, "-"], 1)
    dernier = A.modifier(e, ["v", "combis", 0, "-"], 1)
    c("3 · on retire jusqu'à la dernière, qui reste (« Il faut au moins une combinaison d'efforts. »)",
      [x["nom"] for x in u_de(e)["combis"]] == ["ELU 3 · vent"] and dernier == "Il faut au moins une combinaison d'efforts.", dernier)
    for _ in range(11):
        A.modifier(e, ["v", "combis", "+"], 1)
    trop = A.modifier(e, ["v", "combis", "+"], 1)
    c("3 · douze combinaisons au plus : la treizième est refusée, le bouton « Ajouter » disparaît",
      len(u_de(e)["combis"]) == E.COMBIS_MAXI == 12 and "12 au plus" in (trop or "") and 'data-chemin="v/combis/+"' not in A.resultat(e)["donnees"], trop)
    # (24/12/2026, second audit, ECLI-03) ajouter, retirer, ajouter : le numéro neuf est le premier LIBRE
    e = neuf()
    for ch_ in (["v", "combis", "+"], ["v", "combis", 1, "-"], ["v", "combis", "+"], ["v", "combis", "+"]):
        A.modifier(e, ch_, 1)
    noms_ = [x["nom"] for x in u_de(e)["combis"]]
    c("3 · ajouter, retirer la deuxième, ajouter deux fois : quatre noms différents (« ELU 1 · gravitaire », « ELU 3 », « ELU 2 », « ELU 4 ») — le numéro "
      "de la ligne donnait deux « ELU 3 »", noms_ == ["ELU 1 · gravitaire", "ELU 3", "ELU 2", "ELU 4"], noms_)

    # (24/12/2026, second audit, ECLI-09) un effort d'une note relue qui ne se lit pas : à corriger, comme un autre champ
    def relue(k, x):
        e_ = neuf()
        u_de(e_)["combis"][0][k] = x
        return A.normaliser(json.loads(json.dumps(e_)))

    def bilan(e_):
        b_ = A._bilan(CFG, e_["assemblages"][0])
        return b_["statut"], b_["taux"], [m for _k, m in b_["refus"]]
    faux_ = [(k, x, bilan(relue(k, x))) for k in ("N", "V", "M") for x in ("88 kN", "", None, float("nan"))
             if bilan(relue(k, x)) != ("À corriger", None, [f"ELU 1 · gravitaire, {k} : une valeur est attendue"])]
    e = relue("V", "88 kN")
    r_ = A.resultat(e)
    champ = re.search(r'data-chemin="v/combis/0/V"[^>]*value="([^"]*)"', r_["donnees"])
    try:
        pdf = NA.fichier(e, {"nom": "n"})["nom"]
    except ValueError as err:
        pdf = str(err)
    c("3 · une note relue dont N, V ou M d'une combinaison est « 88 kN », vide ou NaN : « À corriger », aucun taux, le champ nommé et vide, la note PDF "
      "refusée (V lu 0 : « Conforme » 23,7 % au lieu de 50,3)",
      not faux_ and r_["resume"]["taux"] is None and "ELU 1 · gravitaire, V : une valeur est attendue" in net(r_["resultat"]) and champ and champ.group(1) == ""
      and "n'est pas préparée" in pdf and "ELU 1 · gravitaire, V" in pdf, (faux_[:2], pdf))
    c("3 · … le nombre retapé, le joint se vérifie ; un vrai 0 reste un 0",
      A.modifier(e, ["v", "combis", 0, "V"], "88") is None and bilan(e) == bilan(neuf()) and bilan(relue("V", 0)) == bilan(relue("V", "0"))
      and bilan(relue("V", 0))[0] == "Conforme", (bilan(e), bilan(relue("V", 0))))
    c("3 · les nombres de rangées et de colonnes sont bornés par la carte comme par le moteur (COMPTES_MAXI = entrees.ENTIERS) et sont des comptes entiers",
      all(A.COMPTES_MAXI.get(k) == m and k in A.COMPTES and k in CFG.entiers for k, m in E.ENTIERS.items()) and set(E.ENTIERS) == {"nr_s", "nr_i", "nr_w", "nc_w"},
      {k: A.COMPTES_MAXI.get(k) for k in E.ENTIERS})
    e = neuf()
    v0 = dict(u_de(e))
    msgs = {k: A.modifier(e, k.split("/"), x) for k, x in (("v/nr_s", "9"), ("v/nr_s", "2,5"), ("v/nc_w", "6"), ("v/nr_w", "0"), ("v/tpe_s", "-5"),
                                                            ("v/gamma_M2", "0"), ("v/dis_s", "Dessus"), ("v/g_j", ""), ("v/inconnu", "1"))}
    c("3 · refus : 9 rangées, 2,5 rangées, 6 colonnes, 0 rangée, épaisseur négative, γ nul, option inconnue, jeu vide, champ inconnu — saisies intactes",
      all(msgs.values()) and u_de(e) == v0 and "8 au plus" in msgs["v/nr_s"] or "entier" in msgs["v/nr_s"], msgs)
    c("3 · … et le message de la borne nomme le champ : « rangées par côté : 8 au plus »", A.modifier(e, ["v", "nr_s"], "9") == "rangées par côté : 8 au plus (« 9 »)")
    e = neuf()
    A.modifier(e, ["cas_vu"], "1")
    A.modifier(e, ["cas_vu"], "abc")
    c("3 · le choix des efforts dessinés est un état d'écran de l'assemblage (une valeur illisible : la plus chargée)",
      e["assemblages"][0]["cas_vu"] == AC.CAS_GOUVERNANT and "cas_vu" not in u_de(e))

    # ============================================================== 4. le résultat = le moteur
    etat = neuf()
    r = A.resultat(etat)
    R = R_de(etat)
    res = net(r["resultat"])
    par = {nom: (eta, pire) for nom, eta, _ok, pire in Y.taux_par_element(R)}
    lignes_pieces = [f"{nom} " for nom in (VE.G_BS, VE.G_CJ, VE.G_SE, VE.G_BA, VE.G_EC, VE.G_AM)]
    c("4 · une ligne par pièce, dans l'ordre du moteur, chacune avec son taux : 24 · 13 · 16 · 50 · 49 · 48 %",
      all(x in res for x in lignes_pieces) and [C.pct(par[k][0]) for k in ("Boulons de semelle", "Couvre-joints", "Semelles", "Boulons d'âme", "Éclisses", "Âme")]
      == [24, 13, 16, 50, 49, 48] and all(f" {t} % " in res for t in (24, 13, 16, 50, 49, 48)), res[:400])
    c("4 · ce que chaque pièce choisit : « 16 M20 8.8 », « 1 × 280 × 15 ext. », « HEA 280 », « 12 M20 8.8 », « 2 × 290 × 190 × 8 mm »",
      all(x in res for x in ("16 M20 8.8", "1 × 280 × 15 ext.", "HEA 280", "12 M20 8.8", "2 × 290 × 190 × 8 mm")), res[:500])
    c("4 · une ligne par combinaison, avec ses efforts, la vérification qu'elle charge le plus et son taux (50 % et 21 %)",
      "ELU 1 · gravitaire" in res and "N 0 · V 88 · M 22,88 — pression diamétrale – âme" in res and "ELU 2 · soulèvement" in res
      and "N 0 · V −35 · M −12" in res and [C.pct(x.eta) for x in R.cas] == [50, 21], res[600:1000])
    c("4 · la résistance du joint : « Mj,Rd = 96,7 kN·m · 37 % de Mpl,Rd », partielle (EN 1993-1-8 §5.2.3)",
      "Résistance du joint" in res and "= 96,7 kN·m · 37 % de M" in res and "partielle" in res and abs(R.classe.Mj - 96.7) < 0.05 and not R.classe.pleine)
    c("4 · la géométrie : « Tab. 3.3 · 13 pinces et entraxes », conformes", "Tab. 3.3 · 13 pinces et entraxes" in res and len(R.dist) == 13 and R.dist_ok)
    c("4 · l'avis des boulons non précontraints est dit, une fois", res.count("Boulons non précontraints : le joint peut glisser (avis)") == 1)
    vol = r["volets"]
    c("4 · une fenêtre de calcul par pièce, et la géométrie",
      all(A._slug(g) in vol for g in (VE.G_BS, VE.G_CJ, VE.G_SE, VE.G_BA, VE.G_EC, VE.G_AM)) and "geometrie" in vol)
    tv = net(vol)
    c("4 · le détail d'une vérification : ses substitutions telles que le moteur les compose (« 0,6 × 800 × 245/1,25/10³ = 94,08 kN »), "
      "et la combinaison qui la gouverne en première ligne",
      "0,6 × 800 × 245/1,25/10³" in tv and "94,08 kN" in tv and "cas le plus chargé" in tv and "ELU 1 · gravitaire · semelle" in tv, tv[:300])
    # NA4 : une somme terme à terme ne nomme pas deux nombres du même symbole (« J = n·x² + n·y² » : n valait 6 puis 4 ;
    # « d0·(n·y²) − n·d0³/12 » : deux n) — le moteur écrit la forme littérale (« Σx² + Σy² », « d0·Σy² ») que l'écran et
    # la note A3 impriment tous deux
    sx = re.sub(r"\s+", "", tv)
    vues_lit = ("J=Σx²+Σy²=6×30²+4×65²=22300mm²", "Inet=2·tp·(hp³/12−d0·Σy²−n·d0³/12)", "Iw,net=tw·(hw³/12−d0·Σy²−n·d0³/12)")
    c("4 · un symbole, un nombre : « J = Σx² + Σy² = 6 × 30² + 4 × 65² », « Inet = 2·tp·(hp³/12 − d0·Σy² − n·d0³/12) », "
      "« Iw,net = tw·(hw³/12 − d0·Σy² − n·d0³/12) » — plus de « n·x² + n·y² » (n = 6 puis 4) ni de « d0·(n·y²) »",
      all(x in sx for x in vues_lit) and "n·x²" not in sx and "(n·y²)" not in sx,
      [x for x in vues_lit if x not in sx] + re.findall(r"J=[^=]+=|Inet=[^=]+=", sx)[:2])
    from acier.assemblages.poutre_poutre.eclisses import developpement as DVE, formules as FE_
    from acier.note_a3 import developpement as DA3
    note_ = {DA3.colonnes(s)[0] for _c, dev in DA3.developpements(R, DVE.developpement) for s in DA3.substitutions(dev)}
    c("4 · … et la note A3 écrit les mêmes (une source : le moteur, ``verifs``)",
      {"J = Σx² + Σy²", "Inet = 2·tp·(hp³/12 − d0·Σy² − n·d0³/12)", "Iw,net = tw·(hw³/12 − d0·Σy² − n·d0³/12)"} <= note_,
      sorted(x for x in note_ if x.startswith(("J", "Inet", "Iw,net"))))
    doubles = []
    for ex in [None] + [i for i, _l, _d in A.exemples(CFG)]:
        e_ = neuf()
        if ex is not None:
            A.modifier(e_, ["exemple"], ex)
        R_ = R_de(e_)
        for c_ in R_.checks:
            for ligne in (FE_.lignes(R_, c_) if c_.active else []):
                for s in ligne:
                    if getattr(s, "lit", "") or not s.template:
                        continue
                    par = {}
                    for v in s.vals.values():
                        par.setdefault(v[0], set()).add(round(float(v[1]), 9))
                    lit = FE_.morceaux(s)[0][1] if len(FE_.morceaux(s)[0]) > 1 else ""
                    doubles += [(ex, c_.key, s.nom, sym) for sym, vs in par.items() if len(vs) > 1
                                and re.search(r"(?<![\w,])" + re.escape(sym) + r"(?![\w])", lit)]
    c("4 · aucune formule de l'écran (défaut et exemples publiés) ne nomme deux nombres d'un même symbole", not doubles,
      doubles[:4])
    # (réunion de l'étape 5 — la suite SUIT : la liste de mots de la carte est devenue le jeu fermé de la règle commune ; le contrôle
    #  mesure la même chose, contre la règle ouverte d'avant)
    abimes_, restent_ = mots_abimes(ouverte=True), mots_abimes()
    c("4 · les mots des formules s'écrivent comme des mots : « section nette », « assemblage long », « les deux rives » — quatorze s'écrivaient comme des symboles "
      "(« n » indice « ette »), aucun ne reste ; sous la règle ouverte d'avant, ces quatorze-là au moins", not restent_ and MOTS <= abimes_,
      (sorted(restent_), sorted(MOTS - abimes_)))
    c("4 · la fenêtre des boulons d'âme porte le tableau SIGNÉ des efforts par boulon (12 boulons, côté · rangée / colonne, Fx, Fz, F), le plus chargé en gras : 35,16 kN",
      "Effort de chaque boulon d'âme sur les éclisses · ELU 1 · gravitaire" in tv and vol.count("à gauche · ") == 6 and vol.count("à droite · ") == 6
      and "<b>35,16</b>" in vol and abs(max(b["f"] for b in R.cas[0].tab) - 35.16) < 0.01)
    c("4 · les paramètres retenus : longueurs déduites, part de l'âme (7,1 % du moment, 20,1 % de l'effort normal), excentricité e = 75,0 mm, Mj,Rd",
      all(x in tv for x in ("longueur déduite 290 mm", "7,1 % ; 20,1 %", "75,0 mm", "96,7 kN·m = 37 % de M pl,Rd = 261,4 kN·m")), [x for x in ("longueur déduite 290 mm", "7,1 % ; 20,1 %", "75,0 mm") if x not in tv])
    # (relecture, R-03) un plat de 10 en haut, de 20 en bas : le sens le plus faible est M < 0, qui tend le plat du haut — à la main :
    # 0,9 × (280 − 2 × 22) × 10 × 360/1,25 = 611,7 kN × 0,257 = 157,2 kN·m ; sous M > 0, sa compression : 280 × 10 × 235 = 658 kN, 169,1 kN·m
    Rg = R_de(neuf(**{"v/sym": "Non", "v/tpe_s": "10", "v/nr_s": "5", "v/tpe_i": "20", "v/nr_i": "5", "v/combis/0/V": "20", "v/combis/0/M": "40"}))
    P_ = dict(CFG.parametres(Rg))
    c("4 · « Mj,Rd = 157,2 kNm … limitée par » nomme la limite du sens qui donne Mj,Rd (M < 0 : la traction du couvre-joint supérieur), pas celle de M > 0",
      P_["Résistance du joint en flexion Mj,Rd (âme négligée)"].startswith("157,2 kNm = ") and P_["… limitée par"] == "traction – couvre-joint extérieur (semelle supérieure)"
      and abs(Rg.classe.Mj - 0.9 * 236 * 10 * 360 / 1.25 / 1000 * 0.257) < 1e-9 and Rg.classe.pos.limite.startswith("compression"), P_)
    c("4 · ce que la vérification ne couvre pas est écrit au pied des fenêtres (résistance des poutres, hors plan, second ordre, raideur, fatigue)",
      all(x in tv for x in ("Non revérifiés ici", "déversement", "hors du plan", "second ordre", "fatigue")))
    c("4 · les hypothèses : l'acier des poutres et des plats, les boulons, les coefficients, le modèle prudent",
      all(x in tv for x in ("poutres f y = 235", "couvre-joint ext. f y = 235", "éclisses f y = 235", "M20 8.8", "Modèle prudent")), tv[:500])

    # (24/12/2026, second audit, ECLI-03) trois combinaisons « ELU 3 », la plus chargée à la troisième ligne : ses efforts dans
    # l'en-tête et dans la note, son taux sur SA ligne, ses boulons dans le tableau ; chaque nom écrit avec son rang
    e = neuf(**{"v/combis/+": 1})
    for i_, (V_, M_) in enumerate(((88, "22,88"), (15, 5), (185, 20))):
        for k, x in (("nom", "ELU 3"), ("V", str(V_)), ("M", str(M_))):
            A.modifier(e, ["v", "combis", i_, k], x)
    r3 = A.resultat(e)
    R3 = R_de(e)
    res3, tv3 = net(r3["resultat"]), net(r3["volets"])
    lig3 = NO.lignes_entete(R3)[2]
    c("4 · trois combinaisons de même nom : 50 · 9 · 97 % chacune sur sa ligne, V 185 et M 20 dans la bande des vues, dans l'en-tête de la note (« la plus "
      "chargée ») et dans le tableau des boulons d'âme (68,04 kN) ; « ELU 3 (n° 3) » les distingue, menu des efforts dessinés compris",
      [C.pct(x.eta) for x in R3.cas] == [50, 9, 97] and [x[2] for x in A.entete_vue(CFG, u_de(e), R3)[2]] == ["185", "20"]     # (étape 5, la suite SUIT : un effort saisi s'écrit comme dans son champ)
      and all(f"ELU 3 (n° {i_}) {t_} % N 0 · V {v_} · M {m_} — " in res3 for i_, v_, m_, t_ in ((1, 88, "22,88", 50), (2, 15, 5, 9), (3, 185, 20, 97)))
      and "VEd 185,0 kN" in lig3 and "ELU 3 (n° 3) — la plus chargée de 3 combinaisons" in lig3
      and "Effort de chaque boulon d'âme sur les éclisses · ELU 3 (n° 3)" in tv3 and "<b>68,04</b>" in r3["volets"]
      and all(f">ELU 3 (n° {i_})</option>" in r3["donnees"] for i_ in (1, 2, 3)), (res3[600:1100], lig3))

    # ============================================================== 5. les dessins
    vues = {v["cle"]: v for v in r["vues"]}
    c("5 · quatre vues : Élévation, Plan, Coupe, Efforts", [(v["cle"], v["court"]) for v in r["vues"]] == [("elevation", "Élévation"), ("plan", "Plan"), ("coupe", "Coupe"), ("efforts", "Efforts")])
    ra = A.resultat(neuf(**{"v/sym": False, "v/dis_i": E.DEUX}))
    c("5 · semelles différentes : cinq vues, un plan par semelle", [v["cle"] for v in ra["vues"]] == ["elevation", "plan", "plan_inf", "coupe", "efforts"])
    hors, n_cotes, n_pieces, n_clics = [], 0, 0, 0
    for rr in (r, ra):
        chemins = set(re.findall(r'data-chemin="([^"]+)"', rr["donnees"]))
        roles = set(A._selecteurs(CFG))
        for v in rr["vues"]:
            for x in gestes(v["svg"], "data-plan-cote"):
                n_cotes += 1
                if x["chemin"] not in chemins:
                    hors.append((v["cle"], "cote " + x["chemin"]))
            for x in gestes(v["svg"], "data-plan-clic"):
                n_clics += 1
                if x["chemin"] not in chemins:
                    hors.append((v["cle"], "poignée " + x["chemin"]))
            for x in re.findall(r'data-plan-champ="([^"]+)"', v["svg"]):
                n_pieces += 1
                if x not in chemins:
                    hors.append((v["cle"], "champ " + x))
            for x in re.findall(r'data-plan-pk="([^"]+)"', v["svg"]):
                n_pieces += 1
                if x not in roles:
                    hors.append((v["cle"], "sélecteur " + x))
    c(f"5 · sur les dessins, chaque cote ({n_cotes}), chaque pièce ({n_pieces}) et chaque poignée ({n_clics}) cliquable mène à un champ du cadre ou à un sélecteur qui existe",
      not hors and n_cotes >= 40 and n_pieces >= 25 and n_clics >= 8, hors[:4])
    c("5 · la vue Efforts ne se manipule pas (un résultat, pas une saisie)", "data-plan-" not in vues["efforts"]["svg"])
    huit = A.resultat(neuf(**{"v/nr_s": "8"}))
    el8 = {v["cle"]: v for v in huit["vues"]}["elevation"]["svg"]
    clics = {(x["chemin"], x["valeur"]) for x in gestes(el8, "data-plan-clic")}
    c("5 · à huit rangées de semelle, la poignée « + » du groupe se tait ; « − » reste", ("v/nr_s", 9) not in clics and ("v/nr_s", 7) in clics, sorted(clics))
    c("5 · la vue Efforts dessine la combinaison la plus chargée, la dit dans sa légende, et chiffre le boulon le plus chargé : 35,2 kN",
      vues["efforts"]["legende"].startswith("ELU 1 · gravitaire") and "ELU 1 · gravitaire · M = 22,88 kN·m · V = 88,0 kN · N = 0,0 kN" in vues["efforts"]["svg"]
      and "35,2 kN" in vues["efforts"]["svg"] and "compression 89,0 kN · 22,3 kN par boulon" in vues["efforts"]["svg"]
      and "traction 89,0 kN · 22,3 kN par boulon" in vues["efforts"]["svg"])
    e = neuf(**{"cas_vu": "1"})
    ef = {v["cle"]: v for v in A.resultat(e)["vues"]}["efforts"]
    c("5 · … et suit la combinaison choisie : « ELU 2 · soulèvement », semelle supérieure tendue, 14,6 kN au boulon le plus chargé",
      ef["legende"].startswith("ELU 2 · soulèvement") and "ELU 2 · soulèvement · M = −12,00 kN·m" in ef["svg"] and "traction 46,7 kN" in ef["svg"]
      and "14,6 kN" in ef["svg"], ef["legende"])
    sous, lig, bande = A.entete_vue(CFG, u_de(etat), R)
    c("5 · l'en-tête des vues : « Éclisses », les poutres et leur acier, les boulons ; la bande porte V et M de la combinaison la plus chargée",
      sous == "Éclisses" and lig == ["Poutres HEA 280 · S235", "Boulons M20 8.8 · catégorie A"] and bande == [("V", "Ed", "88", "kN"), ("M", "Ed", "22,88", "kN·m")], (sous, lig, bande))     # (V tel que saisi : lot DH, étape 5)

    # ============================================================== 6. le prédimensionnement à l'écran
    c("6 · vérifié : le bloc « Prédimensionnement » suit les vérifications, il dit ce qu'une solution garde (« efforts, profilé et aciers gardés »)",
      "asm-prop" in r["resultat"] and AC.GARDE_SOLUTIONS in res and "À corriger" not in res)
    sel = A.selecteur(etat, "solution")
    X = A.propositions(CFG, u_de(etat))
    c("6 · « Proposer » : une solution par diamètre, la conseillée d'abord — « 20 M20 · semelles 2 × 2 · âme 2 × 1 », 82 %",
      len(X.solutions) >= 5 and AC.nom_solution(X.solutions[0].u) == "20 M20 · semelles 2 × 2 · âme 2 × 1" and "20 M20 · semelles 2 × 2 · âme 2 × 1" in net(sel)
      and AC.SOUS_TITRE_SOLUTIONS in net(sel) and len({AC.nom_solution(s_.u) for s_ in X.solutions}) == len(X.solutions), net(sel)[:300])
    e = avec_combi(0, 150, 120)
    A.modifier(e, ["solution"], AC.nom_solution(A.propositions(CFG, u_de(e)).solutions[0].u))
    Rs = R_de(e)
    c("6 · sous M = 120, V = 150, le joint du bureau est refusé ; « Appliquer » la solution conseillée le rend conforme (M20, 36 boulons), efforts et profilé gardés",
      not R_de(avec_combi(0, 150, 120)).verified and Rs.verified and u_de(e)["boulon_u"] == "M20" and Rs.n_boulons == 36
      and u_de(e)["combis"] == [{"nom": "ELU 1 · gravitaire", "N": 0.0, "V": 150.0, "M": 120.0}] and u_de(e)["profil_P"] == "HEA 280", (Rs.statut, Rs.n_boulons))
    c("6 · une solution inconnue est refusée", "Solution refusée" in (A.modifier(neuf(), ["solution"], "999 M99") or ""))
    # (relecture, R-02) des demi-plats intérieurs : la file écartée de leur bord, « Proposer » trouve ce que l'écran vérifie
    e = neuf(**{"v/profil_P": "IPE 360", "v/dis_s": E.DEUX, "v/combis/0/V": "12", "v/combis/0/M": "72"})
    sel, X = net(A.selecteur(e, "solution")), A.propositions(CFG, u_de(e))
    A.modifier(e, ["solution"], AC.nom_solution(X.solutions[0].u) if X.solutions else "aucune")
    c("6 · IPE 360, « Extérieur + intérieur », M = 72 : quatre solutions, « 22 M16 · semelles 2 × 2 · âme 3 × 1 » d'abord (« aucun boulon ne loge » avant) ; "
      "« Appliquer » donne un joint conforme", "22 M16 · semelles 2 × 2 · âme 3 × 1" in sel and "Aucune solution" not in sel and len(X.solutions) == 4 and R_de(e).verified,
      (sel[:300], R_de(e).statut))
    e = neuf(**{"v/profil_P": "HEM 200", "v/nuance_P": "S355", "v/nuance_s": "S355", "v/nuance_w": "S355", "v/dis_s": E.INT, "v/combis/0/V": "20", "v/combis/0/M": "260"})
    sel = net(A.selecteur(e, "solution"))
    c("6 · HEM 200, M = 260 : aucune solution — le meilleur joint essayé est nommé, avec ce qui y reste au-delà de 100 % (2 × 75 × 40 à 260/0,13 = 2 000 kN)",
      "Aucune solution avec ce profilé. Au mieux, avec 68 M20 · semelles 2 × 8 · âme 2 × 1 : Couvre-joints · intérieurs – traction reste à 139 % (2 000,0 kN > 1 434,8 kN)." in sel, sel[:420])      # (étape 5, la suite SUIT : les milliers séparés)
    e = neuf(**{"v/e1_s": "20"})
    rc = A.resultat(e)
    boutons = re.findall(r'class="asm-ret[^"]*" data-agir data-chemin="([^"]+)" data-valeur="([^"]+)"', rc["resultat"])
    c("6 · une pince trop courte (e1 = 20 mm) : le résultat s'ouvre sur « À corriger · 1 défaut de géométrie », nomme la pince et sa limite, et propose « e1 20 → 30 mm »",
      "À corriger 1 défaut de géométrie" in net(rc["resultat"]) and "20,0 mm < 1,2·d 0 = 26,4 mm" in net(rc["resultat"]) and ("v/e1_s", "30") in boutons
      and net(rc["resultat"]).index("À corriger") < net(rc["resultat"]).index("Vérifications"), boutons)
    A.modifier(e, ["v", "e1_s"], "30")
    c("6 · … la retouche appliquée, le joint est conforme", R_de(e).verified and "À corriger" not in net(A.resultat(e)["resultat"]))
    e = avec_combi(0, 300, 400)
    rs = net(A.resultat(e)["resultat"])
    c("6 · M = 400, V = 300 : aucune solution — c'est la POUTRE qui est nommée (son âme percée), avec « Profilés qui conviennent »",
      "Aucune solution avec ce profilé." in rs and "Âme · contraintes – section nette reste à" in rs and "C'est la POUTRE qui ne suffit pas au droit du joint" in rs
      and 'data-pk="profil_solution"' in A.resultat(e)["resultat"], rs[:400])
    # (le sélecteur n'est ouvert que s'il est OFFERT : un contrôle rougit, il ne plante pas)
    offert = 'data-pk="profil_solution"' in A.resultat(e)["resultat"]
    selp = net(A.selecteur(e, "profil_solution")) if offert else ""
    c("6 · « Profilés qui conviennent · poutres » : les HEA plus hauts, chacun avec sa solution vérifiée ; ceux qui ne conviennent pas sont comptés",
      selp.startswith("Profilés qui conviennent · poutres") and "HEA 450" in selp and "sans solution" in selp, selp[:300])
    if offert:
        CR.choisir_profil(CFG, u_de(e), "HEA 450")
    c("6 · le profilé retenu arrive avec SA solution : le joint est conforme", u_de(e)["profil_P"] == "HEA 450" and R_de(e).verified, R_de(e).statut)
    e = neuf(**{"v/profil_P": "IPE 80"})
    rs = net(A.resultat(e)["resultat"])
    c("6 · IPE 80 : aucun boulon ne loge dans la semelle — c'est dit, sans proposer de profilé de la même famille",
      "Aucun boulon (M12 à M36) ne loge dans la semelle" in rs and 'data-pk="profil_solution"' not in A.resultat(e)["resultat"], rs[:300])
    c("6 · les règles du prédimensionnement sont dans Options, avec le pas des cotes et ce qu'une solution ne change jamais (« la disposition choisie des "
      "couvre-joints »)", all(f'data-chemin="v/{k}"' in d for k in ("eta_c", "k_e1", "k_p1", "k_e2")) and "la disposition choisie des couvre-joints" in html.unescape(d)
      and "essayés, aux cotes multiples de 5 mm (au millimètre si aucun ne convient)" in html.unescape(d) and PR.PAS == (5.0, 1.0))

    # ============================================================== 7. les exemples
    ex = A.exemples(CFG)
    c("7 · quatre exemples à charger : la note du bureau, puis les trois exemples publiés du banc",
      [i for i, _l, _d in ex] == ["BUREAU", "BM1", "BM2", "BM3"] and ex[0][1].startswith("Note du bureau"), [(i, lab) for i, lab, _d in ex])
    e = neuf(**{"v/id_rep": "J7", "v/boulon_u": "M24"})
    A.modifier(e, ["exemple"], "BUREAU")
    Rb = R_de(e)
    c("7 · « Note du bureau » chargée : son seul cas (V = 88, M = 22,88), moment pris à l'axe — les taux de la note (51 % max) ; le repère est gardé",
      u_de(e)["id_rep"] == "J7" and u_de(e)["boulon_u"] == "M20" and len(u_de(e)["combis"]) == 1 and u_de(e)["opt_mx"] == "Non"
      and abs(100 * Rb.eta_max - 50.3) < 0.1 and Rb.verified, (Rb.eta_max, u_de(e)["opt_mx"]))
    charges = []
    for i, _l, _d in ex[1:]:
        A.modifier(e, ["exemple"], i)
        charges.append(A.resultat(e)["resume"]["taux"] is not None)
    c("7 · chaque exemple publié se charge et se calcule", all(charges) and "Exemple inconnu" in (A.modifier(e, ["exemple"], "BM9") or ""))

    # ============================================================== 8. le changement de configuration
    e = A.normaliser({"version": 1, "assemblages": [A.nouvel_assemblage("plat_ame")], "actif": 0})
    for k, x in (("v/id_red", "LL"), ("v/classe_boulon", "10.9"), ("v/id_rep", "P3"), ("v/profil_P", "HEB 300")):
        A.modifier(e, k.split("/"), x)
    A.modifier(e, ["type"], CLE)
    c("8 · un plat d'âme devient un joint par éclisses : son repère, son rédacteur et la classe de ses boulons suivent ; le profilé repart du défaut du joint (HEA 280)",
      (u_de(e)["id_rep"], u_de(e)["id_red"], u_de(e)["classe_boulon"], u_de(e)["profil_P"]) == ("P3", "LL", "10.9", "HEA 280")
      and e["assemblages"][0]["cas_vu"] == AC.CAS_GOUVERNANT and e["assemblages"][0]["visserie"] == E.VISSERIE_DEFAUT and R_de(e) is not None, u_de(e)["profil_P"])
    # les PINCES du prédimensionnement (k·d0) sont propres à chaque configuration : elles ne suivent pas. Une note neuve
    # s'ouvre en doubles cornières (e1 = 1,6·d0) ; passée à « Éclisses » par le menu, elle cherchait ses solutions avec
    # 1,6·d0 et proposait autre chose que le même joint ajouté à la note — le harnais navigateur l'a montré (03/12/2026)
    d_ecl, d_pa = E.defaults(), A.CONFIGS["plat_ame"].E.defaults()
    regles = ("k_e1", "k_p1", "k_e2")
    c("8 · … les pinces du prédimensionnement repartent de celles du joint (e1 = 1,8·d0, pas le 1,6·d0 du plat d'âme) ; le taux cible, lui, suit",
      [u_de(e)[k] for k in regles] == [d_ecl[k] for k in regles] and d_ecl["k_e1"] != d_pa["k_e1"] and u_de(e)["eta_c"] == d_pa["eta_c"]
      and not (set(regles) & set(AC.GARDE)) and "eta_c" in AC.GARDE, [u_de(e)[k] for k in regles])
    menu_ = A.normaliser({"version": 1, "assemblages": [A.nouvel_assemblage("doubles_cornieres")], "actif": 0})
    A.modifier(menu_, ["type"], CLE)
    A.modifier(menu_, ["v", "combis", 0, "M"], "120")
    noms_ = [[AC.nom_solution(s_.u) for s_ in A.propositions(CFG, u_de(x)).solutions] for x in (menu_, neuf(**{"v/combis/0/M": "120"}))]
    c("8 · un joint ouvert par le menu Configuration (depuis la note neuve, en doubles cornières) reçoit les MÊMES solutions que le joint créé directement "
      "— à M = 120 kN·m : « 34 M24 · semelles 2 × 2 · âme 3 × 3 » conseillée, puis « 36 M20 · semelles 2 × 3 · âme 3 × 2 »",
      noms_[0] == noms_[1] and noms_[0][:2] == ["34 M24 · semelles 2 × 2 · âme 3 × 3", "36 M20 · semelles 2 × 3 · âme 3 × 2"], [n[:2] for n in noms_])
    A.modifier(e, ["type"], "platine_about")
    d_pl = A.CONFIGS["platine_about"].E.defaults()
    c("8 · … puis une platine d'about : l'état d'écran du joint est retiré, la visserie par défaut de l'attache revient, et ses pinces sont les SIENNES (e2 = 1,4·d0)",
      "cas_vu" not in e["assemblages"][0] and e["assemblages"][0]["visserie"] == A.VISSERIE_DEFAUT and u_de(e)["id_rep"] == "P3"
      and [u_de(e)[k] for k in regles] == [d_pl[k] for k in regles], [u_de(e).get(k) for k in regles])
    e = neuf(**{"v/id_rep": "J1"})
    A.gerer_elements(e, "dupliquer")
    A.gerer_elements(e, "ajouter")
    c("8 · copier et ajouter : trois joints dans la note, repères « J1 », « J1 (copie) » et le premier libre",
      [A._repere(x, i) for i, x in enumerate(e["assemblages"])][:2] == ["J1", "J1 (copie)"] and len(e["assemblages"]) == 3 and all(x["type"] == CLE for x in e["assemblages"]))

    # ============================================================== 9. la note PDF
    # (29/12/2026, migration vers le seul site, étape 5 — la suite SUIT : la note A4 du joint est retirée — son entrée
    #  ``note.generer_note``, sa page « EFFORTS DANS LES BOULONS · FORMULES », son tableau des seize boulons les plus
    #  chargés, son choix des formules « obligatoires ». Le site n'imprime que la note A3 (``note_a3.generer_note``) :
    #  les contrôles de ce paragraphe lisent désormais CETTE note, sur la même batterie de joints ; ceux qui ne
    #  portaient que sur la mise en page A4 sont partis avec elle — la mesure datée de l'étape en tient le compte.)
    # (27/12/2026, la suite SUIT : « dossier » — le paquet déduit du module d'écran Streamlit — est devenu le champ « paquet »)
    c("9 · le générateur de la note est le « note_a3 » du paquet du joint (registre : « paquet ») ; son bandeau est celui de la classe du joint, "
      "sous-classe du gabarit de la famille",
      NA.module_note(CLE) is N3 and N3.__name__ == RG.trouver(CLE)[1].paquet + ".note_a3" and N3.TYPE.note is NO.Note and issubclass(NO.Note, NP.Note)
      and RG.trouver(CLE)[1].paquet == "acier.assemblages.poutre_poutre.eclisses"
      and RG.trouver("plat_ame")[1].paquet == "acier.assemblages.poutre_poutre.plat_ame")
    d0 = E.defaults()
    batterie = {"défaut": d0, "note du bureau": dict(d0, **B.BUREAU), "extérieur + intérieur": dict(d0, dis_s=E.DEUX, nf_s="4", nr_s=3, w_s=130, p2_s=55, bpi_s=110),
                "semelles différentes, cat. B, service": dict(d0, sym="Non", dis_i=E.DEUX, nr_i=3, tpe_i=12, els="Oui", cat="B", classe_boulon="10.9"),
                "lourd (4 files, 8 combinaisons)": dict(d0, sym="Non", dis_s=E.DEUX, dis_i=E.DEUX, nf_s="4", nf_i="4", nr_s=4, nr_i=4, w_s=130, w_i=130, p2_s=55,
                                                         p2_i=55, bpi_s=110, bpi_i=110, nr_w=3, nc_w=4, els="Oui", cat="C", classe_boulon="10.9",
                                                         combis=[dict(nom=f"ELU {i + 1} · combinaison au nom assez long", N=10.0 * i, V=88.0 - 20 * i, M=22.88 * (1 - i / 3))
                                                                 for i in range(8)]),
                "non vérifié": dict(d0, combis=cas(300, 260, 140), e1_s=20), "sans combinaison": dict(d0, combis=[]),
                "profilé personnalisé": dict(d0, profil_P=PERSO, hP_u=300, bP_u=200, twP_u=9, tfP_u=14, rP_u=18, bpe_s=200, w_s=110, hp_w=220)}
    infos = {"nom_projet": "Essai", "partie": "J1", "date": "03/12/2026", "indice": "A", "visserie": ""}

    def plat(pages):
        return re.sub(r"\s+", " ", " ".join(pages))

    bilan, textes = {}, {}
    for nom, u in batterie.items():
        Rn = M.compute(u)
        for sans in (False, True):
            pdf = N3.generer_note(Rn, dict(infos, **{SANS_TAUX: sans}))
            pages = texte_a3(pdf)
            rendu = N3.dernier_rendu
            imprimes = {x[1] for x in rendu.note.chapitres_imprimes}       # (numéro, clé, …) de chaque chapitre imprimé
            bilan[(nom, sans)] = dict(pages=len(pages), calc=rendu.note.pages, avert=list(N3.derniers_avertissements), echelle=rendu.plan.echelle,
                                      disposition=rendu.plan.disposition, verifie=Rn.verified,
                                      manque=sorted({x.key for x in Rn.checks if x.active} - imprimes), R=Rn)
            textes[(nom, sans)] = pages
    c(f"9 · {len(bilan)} notes A3 ({len(batterie)} joints, avec et sans les taux) : aucune ne déborde (aucun avertissement), chacune a ses pages de calcul puis son "
      "plan de principe",
      all(not b_["avert"] and b_["pages"] == b_["calc"] + 1 and b_["calc"] >= 1 and b_["echelle"] for b_ in bilan.values())
      and all("PLAN DE PRINCIPE" in t_[-1] and "PLAN DE PRINCIPE" not in " ".join(t_[:-1]) for t_ in textes.values()),
      {k: (b_["avert"], b_["pages"], b_["calc"]) for k, b_ in bilan.items() if b_["avert"] or b_["pages"] != b_["calc"] + 1})
    t = textes[("défaut", False)]
    c("9 · le joint par défaut : trois pages — deux de calcul, puis « PLAN DE PRINCIPE » à l'échelle 1:5",
      len(t) == 3 and "joint de continuité par éclisses boulonnées" in t[0] and "PLAN DE PRINCIPE" in t[2]
      and bilan[("défaut", False)]["echelle"] == 5 and "1:5" in t[2], [x[:80] for x in t])
    p1, calc = plat(t[:1]), plat(t[:-1])
    c("9 · page 1 : le bandeau (VÉRIFIÉ, η max 50,3 %, dimensionnant, un taux par pièce), les données (poutres, couvre-joints, éclisses, 28 boulons, efforts), "
      "les hypothèses ; la conclusion, au pied du calcul, donne la résistance du joint",
      all(x in p1 for x in ("VÉRIFIÉ", "η max 50,3 %", "dimensionnant : Pression diamétrale – âme", "Boul. semelle 23,7 %", "Poutres HEA 280 S235 · jeu 10 mm",
                            "Éclisses 2 × 290 × 190 × 8 S235", "Boulons 28 × M20 8.8 cat. A · trous Ø22", "NEd 0,0 kN", "MEd 22,88 kNm", "Modèle prudent"))
      and all(x in calc for x in ("Mj,Rd = 96,7 kNm < Mpl,Rd = 261,4 kNm", "résistance partielle (§5.2.3)")),
      [x for x in ("VÉRIFIÉ", "η max 50,3 %", "Boul. semelle 23,7 %", "Boulons 28 × M20 8.8 cat. A · trous Ø22", "Mj,Rd = 96,7 kNm < Mpl,Rd = 261,4 kNm") if x not in calc])
    c("9 · les chapitres : les formules et leurs substitutions, la combinaison nommée, le taux de la vérification dimensionnante — celui du bandeau",
      all(x in calc for x in ("Fv,Rd = αv·fub·A/γM2 = 0,6 × 800 × 245/1,25/10³ = 94,08 kN", "ELU 1 · gravitaire", "Mw = |MEd|·Iw/I = 22,88 × 0,0708 = 1,621 kNm",
                              "η = Fv,Ed/Fb,Rd = 35,16/69,94 = 50,3 %")),
      [x for x in ("0,6 × 800 × 245/1,25/10³ = 94,08 kN", "ELU 1 · gravitaire", "35,16/69,94 = 50,3 %") if x not in calc])
    natures = set(re.findall(r"\[((?:EC \+ )?(?:COMP|INT))\]", calc))
    c("9 · les titres des chapitres disent la NATURE d'une vérification qui n'est pas l'Eurocode seul (« [EC + COMP] », « [COMP] », « [EC + INT] ») ; "
      "la légende des références les explique, écrite en entier",
      {"EC + COMP", "COMP", "EC + INT"} <= natures and "[COMP] : modèle d'un guide ; [INT] : interprétation." in p1, natures)
    manque = {k: b_["manque"] for k, b_ in bilan.items() if b_["manque"]}
    c("9 · dans chaque note, CHAQUE vérification active du moteur a son chapitre imprimé (la note A3 n'en choisit aucune : elle les écrit toutes) — le joint "
      "lourd en prend plus de pages que le joint par défaut",
      not manque and all(b_["R"].checks for k, b_ in bilan.items() if k[0] != "sans combinaison")
      and bilan[("lourd (4 files, 8 combinaisons)", False)]["calc"] > bilan[("défaut", False)]["calc"], manque)
    tl = textes[("lourd (4 files, 8 combinaisons)", False)]
    plan_l = re.sub(r"\s+", "", tl[-1])                       # (les titres des vues sont écrits lettre à lettre : « S E M E L L E … »)
    c("9 · le joint lourd : quatre vues au plan de principe (un plan par semelle), l'élévation en tête, à l'échelle 1:5",
      "SEMELLESUPÉRIEURE" in plan_l and "SEMELLEINFÉRIEURE" in plan_l and "COUPE" in plan_l and "ÉLÉVATION" in plan_l
      and bilan[("lourd (4 files, 8 combinaisons)", False)]["echelle"] == 5 and "1:5" in tl[-1]
      and bilan[("lourd (4 files, 8 combinaisons)", False)]["disposition"] != bilan[("défaut", False)]["disposition"],
      bilan[("lourd (4 files, 8 combinaisons)", False)]["disposition"])
    tk = plat(textes[("non vérifié", False)])
    c("9 · un joint non vérifié a sa note : « NON VÉRIFIÉ » au bandeau, sa conclusion, et ses alertes nommées dans les réserves",
      "NON VÉRIFIÉ" in tk and "ASSEMBLAGE NON VÉRIFIÉ" in tk and "Tab. 3.3 — Semelles – e1 (bout du couvre-joint) : 20,0 mm < 1,2·d0 = 26,4 mm" in tk, tk[:300])
    tv_ = plat(textes[("sans combinaison", False)])
    c("9 · sans combinaison, la note se fait encore et le dit (« Aucune combinaison d'efforts »)", "Aucune combinaison d'efforts" in tv_)
    pct_res = re.compile(r"\d+(?:,\d+)?\s*%")
    restes = {}
    for (nom, sans), pages in textes.items():
        if sans:
            # (aucun pourcentage du tout : la part de l'âme s'écrit en rapport, « Iw/I = 22,88 × 0,0708 », l'avis de
            # résistance minimale compare deux moments — une phrase à « % » sortait coupée par le masque des taux)
            trouves = [m for pg in pages[:-1] for m in pct_res.findall(pg)]
            if trouves:
                restes[nom] = trouves[:4]
    calc_s = plat(textes[("défaut", True)][:-1])
    c("9 · la note SANS les taux : plus un seul « % » dans ses pages de calcul (ni η max, ni taux par pièce, ni fin de chapitre) — les verdicts « OK » restent, "
      "la résistance du joint et la part de l'âme (« Iw/I = 22,88 × 0,0708 ») s'écrivent sans pourcentage",
      not restes and " OK " in calc_s and "Mj,Rd = 96,7 kNm < Mpl,Rd" in calc_s and "%" in calc
      and all("Mw = |MEd|·Iw/I = 22,88 × 0,0708" in x for x in (calc, calc_s)), restes)
    faible = M.compute(dict(d0, boulon_u="M12", classe_boulon="4.6", nr_s=1, e1_s=30, e1b_s=30))
    tf_ = {s_: plat(texte_a3(N3.generer_note(faible, dict(infos, **{SANS_TAUX: s_})))[:-1]) for s_ in (False, True)}
    c("9 · un joint sous le quart de la résistance de la poutre : son avis s'imprime ENTIER, avec ou sans les taux (« Mj,Rd = … kNm < 0,25·Mpl,Rd = … kNm »)",
      all("Joint sous le quart de la résistance de la poutre (avis)" in tf_[s_] and re.search(r"Mj,Rd = [\d,]+ kNm < 0,25·Mpl,Rd = [\d,]+ kNm", tf_[s_]) for s_ in (False, True))
      and not pct_res.search(tf_[True]), tf_[True][:300])
    sept = textes[("semelles différentes, cat. B, service", False)][0]
    c("9 · sept pièces au bandeau (service vérifié) : la phrase du verdict s'écrit en entier (« … (Tab. 3.3) · géométrie non valide »), les sept taux "
      "des pièces la suivent, à une décimale",
      re.search(r"dimensionnant : .*\(Tab\. 3\.3\) · géométrie non valide\s*\n", sept) is not None and "…" not in sept.split("Poutres HEA", 1)[0].split("η max", 1)[1].split("\n", 1)[0]
      and re.search(r"Boul\. semelle \d+,\d %.*Service \d+,\d %", sept) is not None
      and [len(re.findall(r"\d+,\d %", x)) for x in sept.split("\n") if x.startswith("Boul. semelle")] == [7], sept[:700])
    e = neuf(**{"v/id_rep": "J1"})
    A.gerer_elements(e, "ajouter")
    A.modifier(e, ["v", "sym"], False)
    A.modifier(e, ["type"], "plat_ame")
    f = NA.fichier(e, {"nom": "Joints", "chantier": "Essai", "indice": "A", "date": "03/12/2026"})
    pdf = base64.b64decode(f["base64"])
    ts = texte_pdf(pdf)
    c("9 · la note du SITE (garde, récapitulatif, un joint par éclisses puis un plat d'âme) : le joint y a ses trois pages, entre le récapitulatif et le plat d'âme",
      f["nom"] == "Note de calcul - Joints.pdf" and pdf[:5] == b"%PDF-" and sum("joint de continuité par éclisses boulonnées" in x for x in ts) >= 3
      and any("plat d'âme soudé" in x for x in ts) and "Récapitulatif" in " ".join(ts[:3]) and NA.PR.nombre_de_pages(pdf) == len(ts), (f["nom"], len(ts)))
    releve = NA.etat_releve()
    c("9 · la note que la construction du site relève passe par les huit générateurs", CLE in [x["type"] for x in releve["assemblages"]] and len({x["type"] for x in releve["assemblages"]}) == 8)
    return out


def _autres_valeurs(k, v):
    """Des valeurs admises AUTRES que ``v`` pour le champ ``k`` : les autres options d'un choix, un texte, des nombres
    voisins puis éloignés (une fourrure de 5 mm ne change rien, une de 12 mm oui : il suffit qu'UNE valeur agisse)."""
    f = E.CHAMPS[k]
    if f["t"] == "s":
        return [o for o in f["o"] if o != v and o != PERSO][:6]
    if f["t"] == "x":
        return ["ZZ-" + k]
    if v is None:
        return [300, 12, 1.2]
    return [round(v * 1.1, 3), v + 1, round(v * 2, 3), round(v * 0.8, 3), v + 10, 12]


def controles_champs():
    """« Chaque donnée change le dessin ou le résultat » (cahier des charges du module) : pour chaque champ du cadre,
    dans un état où il est visible, il existe une autre valeur admise qui change ce que l'écran montre (résultat,
    fenêtres, dessins), ce que « Proposer » propose (les règles du prédimensionnement) ou ce que la note imprime (le
    rédacteur). Un champ qui ne change rien est un champ MORT : β_w l'était (un joint boulonné n'a pas de soudure)."""
    def ecran(e):
        r = A.resultat(e)
        return (r["resultat"], r["volets"], "".join(v["svg"] for v in r["vues"]))

    def solutions(e):
        return tuple((AC.nom_solution(s_.u), round(s_.eta, 4), tuple(sorted((k, v) for k, v in s_.u.items() if k[:2] in ("e1", "p1", "e2", "p2", "w_"))))
                     for s_ in A.propositions(CFG, u_de(e)).solutions)

    def note(e):
        return " ".join(texte_pdf(base64.b64decode(NA.fichier(e, {"nom": "n"})["base64"])))

    def essayer(e0, k, base, lire):
        for x in _autres_valeurs(k, u_de(e0)[k]):
            e1 = copy.deepcopy(e0)
            if not A.modifier(e1, ["v", k], x if isinstance(x, (bool, str)) else str(x).replace(".", ",")) and lire(e1) != base:
                return x
        return None

    etats = {"défaut": {}, "semelles différentes": {"v/sym": False}, "intérieur": {"v/dis_s": E.INT}, "extérieur + intérieur, 4 files": {"v/dis_s": E.DEUX, "v/nf_s": "4"},
             "inférieure à 4 files": {"v/sym": False, "v/nf_i": "4", "v/dis_i": E.INT}, "catégorie B": {"v/cat": "B"}, "catégorie C": {"v/cat": "C"},
             "service": {"v/els": True}, "profilé personnalisé": {"v/profil_P": PERSO}, "acier personnalisé": {"v/nuance_w": PERSO}}
    complements = {"profilé personnalisé": (("hP_u", 300), ("bP_u", 200), ("twP_u", 9), ("tfP_u", 14), ("rP_u", 18), ("bpe_s", 200), ("w_s", 110), ("hp_w", 220)),
                   "acier personnalisé": (("fy_u", 300), ("fu_u", 450))}
    vivants, vus = {}, set()
    for nom, chg in etats.items():
        e0 = neuf(**chg)
        for k, x in complements.get(nom, ()):
            A.modifier(e0, ["v", k], str(x))
        base_e, base_s, base_n = ecran(e0), None, None
        for k in sorted(k for k in E.CHAMPS if E.champ_visible(u_de(e0), k)):
            vus.add(k)
            if k in vivants:
                continue
            if essayer(e0, k, base_e, ecran) is not None:
                vivants[k] = "écran"
                continue
            base_s = solutions(e0) if base_s is None else base_s
            if essayer(e0, k, base_s, solutions) is not None:
                vivants[k] = "propositions"
            elif E.CHAMPS[k]["t"] == "x":
                base_n = note(e0) if base_n is None else base_n
                if essayer(e0, k, base_n, note) is not None:
                    vivants[k] = "note"
    morts = sorted(vus - set(vivants))
    par = {q: sorted(k for k, v in vivants.items() if v == q) for q in ("propositions", "note")}
    # « Projet » et « Date » de l'assemblage : la note du SITE écrit ceux de la NOTE (décision du 09/11/2026, commune aux
    # huit configurations — tests/test_note_assemblages.py § 6) ; ce sont les deux seules exceptions, nommées
    return [(f"11 · chaque donnée du cadre ({len(vus)} champs, {len(etats)} états) change le dessin ou le résultat — ou les propositions (taux cible, "
             "pinces k·d0), ou la note (rédacteur) ; aucun champ mort, hors le « Projet » et la « Date » de l'assemblage, que la note du site "
             "remplace par ceux de la note", vus == set(E.CHAMPS) and morts == ["id_date", "id_projet"]
             and par == {"propositions": ["eta_c", "k_e1", "k_e2", "k_p1"], "note": ["id_red"]}, (morts, par))]


def muter(nom, ancien, nouveau, attendu, jeu=None):
    """Les contrôles (``jeu`` : ``controles`` par défaut) qui rougissent quand le texte ``ancien`` du fichier ``nom``
    devient ``nouveau`` ; None si le texte n'y est pas une seule fois. Les attributs du module sont remplacés par ceux
    du module muté le temps des contrôles — la configuration enregistrée (``A.CONFIGS``) avec eux —, puis remis, quoi
    qu'il arrive."""
    orig = MUTABLES[nom]
    src = open(orig.__file__, encoding="utf-8").read()
    if src.count(ancien) != 1:
        return None
    garde, cfg0 = dict(vars(orig)), dict(A.CONFIGS)
    suite = [(dep, dict(vars(dep))) for dep in REJOUES.get(nom, ())]
    m = types.ModuleType(orig.__name__)
    m.__file__, m.__package__ = orig.__file__, orig.__package__
    try:
        exec(compile(src.replace(ancien, nouveau), orig.__file__, "exec"), vars(orig) if nom in EN_PLACE else m.__dict__)
        # la carte rejouée repart d'un registre VIDE (les modules des configurations, déjà chargés, ne s'enregistrent pas
        # une seconde fois) : elle reçoit les configurations en place — sinon la mutation « rougirait » par une
        # KeyError du harnais, sans rien prouver
        if nom == "carte":
            m.CONFIGS.update(cfg0)
        for k, v in vars(m).items():
            if not k.startswith("__"):
                setattr(orig, k, v)
        for dep, _g in suite:               # rejoués DANS leur propre module : leurs fonctions y gardent leurs mémoires
            exec(compile(open(dep.__file__, encoding="utf-8").read(), dep.__file__, "exec"), vars(dep))
        globals()["CFG"] = A.CONFIGS[CLE]
        rouges = MU.rouges(jeu or controles, attendu=attendu)
    except Exception as e:  # noqa: BLE001 — une mutation qui fait planter un contrôle le fait rougir
        rouges = [f"exception {type(e).__name__}: {e}"]
    finally:
        for mod_, g_ in [(orig, garde)] + suite:
            for k in [k for k in vars(mod_) if k not in g_]:
                delattr(mod_, k)
            for k, v in g_.items():
                setattr(mod_, k, v)
        A.CONFIGS.clear()
        A.CONFIGS.update(cfg0)
        globals()["CFG"] = A.CONFIGS[CLE]
        A._RECHERCHE.clear()
        CR._FAITES.clear()
        CR._PAR_PROFIL.clear()
    return rouges


MUTATIONS = [
    ("formules", "    if lit and len(parts) > 1 and parts[1] == KIT.litteral(s):\n", "    if False:\n",
     "l'écran sans la forme littérale du moteur (« J = n·x² + n·y² » revient)", "4 ·"),
    ("continuite", "        if len(lst) == 1:\n            return \"Il faut au moins une combinaison d'efforts.\"\n", "        if False:\n            return \"\"\n",
     "la dernière combinaison retirée", "3 ·"),
    ("continuite", "        if len(lst) >= EEC.COMBIS_MAXI:\n", "        if len(lst) >= 99:\n", "une treizième combinaison acceptée", "3 ·"),
    ("continuite", "    return {\"nom\": f\"ELU {next(n for n in range(1, len(pris) + 2) if n not in pris)}\",", "    return {\"nom\": f\"ELU {len(u['combis']) + 1}\",",
     "une combinaison neuve au numéro de sa ligne (deux « ELU 3 »)", "3 ·"),
    ("continuite", " refus=_efforts_refuses,", "", "un effort illisible d'une note relue jamais demandé", "3 ·"),
    ("continuite", "    return _table_efforts(R, R.cas_de.get(\"bv_w\", R.cas_gouv))\n", "    return _table_efforts(R, 0)\n", "le tableau des boulons d'une autre combinaison", "4 ·"),
    ("continuite", "    cas = vu if 0 <= vu < len(R.cas) else None\n", "    cas = None\n", "la vue Efforts sourde à la combinaison choisie", "5 ·"),
    ("continuite", "    retouchables=RETOUCHABLES, grilles=GRILLES,", "    retouchables=frozenset(), grilles=GRILLES,", "aucune retouche proposée", "6 ·"),
    ("continuite", "    return \"profil_P\" if (b is not None and b.gov is not None) else None\n", "    return None\n", "« Profilés qui conviennent » jamais offert", "6 ·"),
    ("continuite", "    if g.grp in (VEC.G_SE, VEC.G_AM) or g.key.startswith((\"els_se\", \"els_am\")):\n", "    if False:\n", "la poutre jamais nommée quand elle bloque", "6 ·"),
    ("continuite", "f\"Au mieux, avec {C.esc(A.ecrite(nom_solution(b.u)))} : \"", "\"Tous les diamètres ont été essayés : au mieux, \"", "le meilleur joint essayé jamais nommé", "6 ·"),
    # (étape 6, 29/12/2026 — la suite SUIT : l'écran lit la note du bureau dans les exemples de la famille (XEC), plus dans son banc)
    ("continuite", "    out = [(\"BUREAU\", \"Note du bureau · HEA 280, V 88 · M 22,88\", dict(d, **XEC.BUREAU))]\n", "    out = []\n", "la note du bureau absente des exemples", "7 ·"),
    ("continuite", "    if len(R.cas) > 1:\n        for i, c in enumerate(R.cas):\n", "    if False:\n        for i, c in enumerate(R.cas):\n", "les lignes par combinaison retirées", "4 ·"),
    # (réunion de l'étape 5 — la suite SUIT : la liste de mots de la carte, que cette mutation amputait de « nette », est devenue le jeu
    #  FERMÉ de la règle commune ; la même faute s'y écrit en rouvrant la règle — tout mot court redevient un symbole)
    ("commun", "    return base in _GREC and len(reste) <= 5\n", "    return len(mot) <= 5\n", "« section nette » écrite comme un symbole (la règle rouverte)", "4 ·"),
    ("continuite", "cl.pire.limite + \" (semelle \" + cl.pire.semelle + \")\"", "cl.pos.limite + \" (semelle \" + cl.pos.semelle + \")\"", "la limite de M > 0 écrite sous un Mj,Rd de M < 0", "4 ·"),
    ("continuite", "    if grp != VEC.G_BA or not R.cas:\n        return \"\"\n", "    if True:\n        return \"\"\n", "le tableau des efforts par boulon retiré", "4 ·"),
    ("continuite", "[\"id_rep\", (\"aide\", C.esc(DOMAINE))]", "[\"id_rep\"]", "le domaine d'emploi effacé", "2 ·"),
    ("continuite", "\"gamma_M2n\", \"gamma_M3\", \"gamma_M3s\", \"expo\", \"fy_u\", \"fu_u\", \"bw_u\", \"eta_c\"})", "\"gamma_M2n\", \"gamma_M3\", \"gamma_M3s\", \"expo\", \"fy_u\", \"fu_u\", \"bw_u\", \"eta_c\", \"k_e1\", \"k_p1\", \"k_e2\"})",
     "les pinces du prédimensionnement héritées d'une autre configuration", "8 ·"),
    ("carte", "    dessins = cfg.vues(R, niveau, _hl(R), el) if getattr(cfg, \"vues_avec_etat\", False) else cfg.vues(R, niveau, _hl(R))\n",
     "    dessins = cfg.vues(R, niveau, _hl(R))\n", "l'état d'écran non passé aux vues", "5 ·"),
    ("carte", "                \"nr_s\": 8, \"nr_i\": 8, \"nr_w\": 8, \"nc_w\": 5}", "                \"nr_s\": 9, \"nr_i\": 8, \"nr_w\": 8, \"nc_w\": 5}",
     "neuf rangées admises par la carte, huit par le moteur", "3 ·"),
    # (29/12/2026, migration, étape 5 — la suite SUIT : « la page des efforts jamais ouverte » et « le tableau des efforts
    #  sans limite » abîmaient la mise en page A4 du joint, retirée ; « sept pièces qui coupent la phrase du verdict »
    #  aussi : sur la page A3 le verdict a la place sans repli — mesuré sur le joint à sept pièces, il finit à
    #  x = 571 pt et les taux des pièces commencent à x = 754 pt, sur une page de 1 191 pt ; avec ou sans
    #  ``PIECES_A_LA_LIGNE`` la page est la même. Les autres portent désormais sur la note A3 — la légende y est celle
    #  du type, ``note_a3.TYPE``)
    ("note", "        return phrase_resistance(R)\n", "        return \"\"\n", "la résistance du joint absente de la conclusion", "9 ·"),
    ("note_a3", "legende=LEGENDE_REFERENCES, notations=NOTATIONS,", "legende=LEGENDE_REFERENCES.split(\" ; [COMP]\")[0] + \".\", notations=NOTATIONS,",
     "la légende qui n'explique plus [COMP] ni [INT]", "9 ·"),
    # (29/12/2026, étape 5 — la suite SUIT : « la part de l'âme écrite en pourcentage dans la note sans les taux » abîmait
    #  la parenthèse « (Iw/I = 0,071) » des hypothèses, que la note A4 imprimait ; la note A3 rend les hypothèses sobres
    #  et retire cette parenthèse (``note_a3_mots._VALEURS_DU_CALCUL``) : la part de l'âme ne s'y lit plus qu'au
    #  chapitre, « Mw = |MEd|·Iw/I = 22,88 × 0,0708 », que le contrôle 9 « la note SANS les taux » garde)
]


# (jouées sur ``controles_champs`` seul) l'écran qui n'écoute plus une donnée : elle devient un champ mort
MUTATIONS_CHAMPS = [
    ("continuite", "E=EEC, calculer=MEC.compute, S=YEC,", "E=EEC, calculer=(lambda u: MEC.compute(dict(u, filet=\"Oui\"))), S=YEC,",
     "le plan de cisaillement « dans le filet » que l'écran n'écoute plus", "11 ·"),
]


if __name__ == "__main__":
    OK, KO = [], []
    for nom, ok, info in controles():
        (OK if ok else KO).append((nom, info))
        print(("  OK    " if ok else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not ok else ""))
    print("\n=== 10 · Mutations : chaque règle abîmée fait rougir son contrôle")
    for fichier, ancien, nouveau, quoi, attendu in MUTATIONS:
        rouges = muter(fichier, ancien, nouveau, attendu)
        # (un CONTRÔLE doit rougir : une exception levée par le harnais n'est pas une preuve — trois mutations
        # « passaient » ainsi à la première écriture de cette suite, sans rien garder)
        ok = bool(rouges) and any(x.startswith(attendu) for x in rouges)
        nom = f"10 · mutation « {quoi} » ({fichier}) : un contrôle « {attendu} » rougit"
        (OK if ok else KO).append((nom, "texte introuvable" if rouges is None else rouges[:3]))
        print(("  OK    " if ok else "  ECHEC ") + nom + ("" if ok else f"   [{'texte introuvable' if rouges is None else rouges[:3]}]"))
    print("\n=== 11 · Chaque donnée agit")
    for nom, ok, info in controles_champs():
        (OK if ok else KO).append((nom, info))
        print(("  OK    " if ok else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not ok else ""))
    for fichier, ancien, nouveau, quoi, attendu in MUTATIONS_CHAMPS:
        rouges = muter(fichier, ancien, nouveau, attendu, controles_champs)
        ok = bool(rouges) and any(x.startswith(attendu) for x in rouges)
        nom = f"11 · mutation « {quoi} » ({fichier}) : le contrôle « {attendu} » rougit"
        (OK if ok else KO).append((nom, "texte introuvable" if rouges is None else rouges[:3]))
        print(("  OK    " if ok else "  ECHEC ") + nom + ("" if ok else f"   [{'texte introuvable' if rouges is None else rouges[:3]}]"))
    apres = [n for n, ok, _ in controles() if not ok]
    ok = apres == [n for n, _i in KO if not n.startswith(("10", "11"))]
    (OK if ok else KO).append(("10 · après les mutations, l'écran est revenu", apres[:3]))
    print(("  OK    " if ok else "  ECHEC ") + "10 · après les mutations, l'écran est revenu")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:400])
    sys.exit(1 if KO else 0)
