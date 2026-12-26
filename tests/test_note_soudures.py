# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Soudures » sur le site (api_web/soudures.telecharger → api_web/note_cas.py → le générateur A3,
``acier/soudures/note.generer_document``), vérifiée en Python ordinaire (NA4 4/7, 13/12/2026 : le test SUIT la note au gabarit
A3 des notes acier ; avant, la note « à la main », une feuille A4 et ses annexes par cas).

- TOUTE la note en un PDF : la garde (son sommaire : la phrase et la page de chaque cas), puis les pages de chaque cas, dans
  l'ordre de la liste ; le texte de chaque page est celui de la note de ce cas faite SEULE par le générateur ;
- PARITÉ avec l'écran du site, cas par cas : le calcul que la note refait (``Calcul``) rend le statut, le taux, le point
  gouvernant et le taux de chaque cordon du moteur de l'écran ; la phrase, le verdict, le point et ses ex æquo, la gorge et
  le taux de chaque cordon, le transport en G et les nombres du point qui gouverne s'écrivent dans les pages du cas ; les
  lectures des autres méthodes (que la carte montre) sont au récapitulatif, en information ;
- l'identification : TOUJOURS celle de la note du site (nom, chantier, indice, date), avec la correspondance de la note
  de la poutre ; celle que porte l'état (un fichier Streamlit) ne s'imprime pas ;
- le routeur la rend en base 64, nommée d'après la note ; un autre fichier est refusé ; une note qui déborde est
  refusée, jamais tronquée ;
- MUTATIONS (chacune doit faire rougir un contrôle) : un cas oublié, des infos mal transmises ;
- comme dans le navigateur : la note se fait sans fontTools ni accélérateurs C, avec le Pillow factice et les polices
  du paquet ; son texte est celui de CPython ; les fichiers du dépôt qu'elle charge en plus de l'écran sont ceux que
  ``soudures.NOTE.fichiers`` déclare.

    python3 tests/test_note_soudures.py
"""
import base64
import copy
import html
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

import note_cas_outils as O  # noqa: E402
from acier.soudures import affichage as AF  # noqa: E402
from acier.soudures import configurations as CF  # noqa: E402
from acier.soudures import controles as CT  # noqa: E402
from acier.soudures import criteres as K  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from acier.soudures import note_calcul as LN  # noqa: E402
from acier.soudures import developpement as DV  # noqa: E402
from acier.note_a3 import developpement as D  # noqa: E402
from acier.note_a3 import recapitulatif as RC  # noqa: E402
from api_web import soudures_carte as CA  # noqa: E402
from api_web import soudures_phrase as SP  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import note_cas as NC  # noqa: E402
from api_web import routeur as R  # noqa: E402
from api_web import soudures as S  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def faire(*saisies, base=None):
    """Une note construite par les saisies de l'écran (sur le cas OUVERT) ; ``"+"`` ajoute un cas."""
    e = copy.deepcopy(base) if base else S.normaliser(S.nouvel_etat())
    for ch, v in saisies:
        if ch == "+":
            S.gerer_elements(e, "ajouter")
            continue
        m = S.modifier(e, ch, v)
        assert m is None, (ch, v, m)
    return S.normaliser(e)


ETATS = {
    # (07/12/2026, RS5 — le test SUIT la note neuve sans cas par défaut, décision § 18.2 : la console C3 d'avant, posée par
    #  le chemin de l'écran ; 24/12/2026, CROI-07 — il SUIT : un gabarit n'a plus de charge d'exemple, celle d'avant est saisie)
    "neuve (console C3, Eurocode)": faire((["config"], "C3"), (["efforts", "V"], 60)),
    "trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES": faire(
        (["nom"], "Poteau P1"), (["config"], "C5"), (["params", "profil"], "IPE 300"), (["methode", "mode"], K.ELS),
        (["efforts", "My"], 40), (["efforts", "Vz"], 80), ("+", None), (["nom"], "Gousset"), (["config"], "C8"), (["efforts", "Vy"], 30), (["efforts", "Mx"], 9),
        ("+", None), (["nom"], "Éclisse"), (["config"], "C1"), (["efforts", "N"], 400)),
    "tube C6 en pénétration partielle, identification saisie": faire(
        (["config"], "C6"), (["params", "jonction"], "partielle"), (["efforts", "N"], 100), (["efforts", "Vz"], 20), (["efforts", "My"], 5),
        (["identification", "projet"], "Hall B"), (["identification", "partie"], "Portiques"), (["identification", "indice"], "C")),
    "C2 pleine pénétration (NON CONFORME), puis C7 bout à bout et C4 plat": faire(
        (["config"], "C2"), (["params", "jonction"], "pleine"), (["efforts", "N"], 50), (["efforts", "M"], 1), ("+", None), (["config"], "C7"),
        (["efforts", "N"], 200), ("+", None), (["config"], "C4"), (["efforts", "V"], 50)),
}
INFOS = {"nom": "Assemblages soudés", "chantier": "Usine Nord", "indice": "B", "date": "01/02/2026"}
TX = AF.taux_texte          # le taux écrit : la règle UNIQUE du module, à l'écran comme dans la note (avant : O.pct_note, « :.0f »)


def nombre(t: str) -> float:
    return float(t.replace("−", "-").replace(" ", "").replace(" ", "").replace(" ", "").replace(",", "."))


def par_cas(e, octets):
    """Les pages de chaque cas dans la note entière : la garde d'abord (et, à plusieurs cas, le récapitulatif : 13/12/2026,
    ``recapitulatif.pages``), puis, cas par cas, les pages de la note du cas faite SEULE par le générateur (sans sa garde)
    — [(début, n)] ; et les écarts de texte entre les deux."""
    tx = O.pages(octets)
    ecarts, p, debuts = [], 1 + RC.pages(len(e["cas"])), []
    for i, c in enumerate(e["cas"]):
        seul = O.pages(NT.generer_note(e, c, NC.infos_du_cas(S.NOTE, e, c, INFOS)))[1:]
        debuts.append((p, len(seul)))
        for j, t in enumerate(seul):
            if p + j >= len(tx) or tx[p + j] != t:
                ecarts.append(f"cas {i + 1} « {c.get('nom')} », page {j + 1} : le texte n'est pas celui du cas seul")
        p += len(seul)
    if p != len(tx):
        ecarts.append(f"{len(tx)} pages pour {p} attendues (la garde, le récapitulatif à plusieurs cas, les pages de chaque cas)")
    return debuts, ecarts


# 1. la note de toute la note : un PDF, la garde puis les pages de chaque cas, chacune celle du cas seul
# (NA4 4/7, 13/12/2026 — le test SUIT la note au gabarit A3 : le générateur fait le document entier, ``generer_document`` : la
#  garde (son sommaire : la phrase et la page de chaque cas), puis une page de calcul par cas — deux au plus. Avant, la note
#  « à la main » : une feuille A4 et ses annexes par cas, posées par note_cas)
NOTES, DEBUTS = {}, {}
for nom, e in ETATS.items():
    f, octets, _ks = O.note_et_tailles(S, e, INFOS)
    NOTES[nom] = octets
    DEBUTS[nom], ecarts = par_cas(e, octets)
    n = len(e["cas"])
    garde = O.norm(O.pages(octets, brut=True)[0])
    chk(f"{nom} : un PDF A3 ({len(O.pages(octets))} pages : la garde, puis {' + '.join(str(k) for _d, k in DEBUTS[nom])} pour {n} cas), "
        "nommé d'après la note ; le sommaire de la garde nomme chaque cas par sa phrase et sa page",
        octets[:5] == b"%PDF-" and f["nom"] == "Note de calcul - Assemblages soudés.pdf"
        and all(1 <= k <= 2 for _d, k in DEBUTS[nom])
        and all(O.norm(D.unites(SP.texte(c, ET.verifier(c), c.get("nom") or ""))) in garde and f"page {d + 1}" in garde
                for c, (d, _k) in zip(e["cas"], DEBUTS[nom])), (f["nom"], DEBUTS[nom], garde[-300:]))
    chk(f"{nom} : chaque page est celle du cas fait seul par le générateur", not ecarts, ecarts[:3])
nok = [(nom, c["nom"]) for nom, e in ETATS.items() for c in e["cas"] if ET.verifier(c)["statut"] == ET.NOK]
chk(f"les états d'essai comptent des cas NON CONFORMES ({len(nok)}) et huit configurations différentes",
    len(nok) >= 2 and len({c["config"] for e in ETATS.values() for c in e["cas"]}) >= 7, nok)

# 2. la parité avec l'écran du site
# (NA4 4/7 — le test SUIT la note A3 : la même PHRASE titre l'écran et la page (R2) ; le verdict de la carte (son taux, son
#  statut, le point et TOUS ses ex æquo) est celui du bandeau ; chaque cordon y a la gorge et le taux de l'écran ; les nombres
#  du point qui gouverne — |q|, σ⊥, τ⊥, τ∥ — sont ceux du moteur de l'écran, écrits comme toute valeur remplacée des notes A3
#  (quatre chiffres significatifs ; la carte en écrit deux décimales) ; chaque ligne du transport en G est imprimée)
ecarts, comparaisons, n_cas, n_tr, n_pt = [], 0, 0, 0, 0
for nom, e in ETATS.items():
    tx, brut = O.pages(NOTES[nom]), O.pages(NOTES[nom], brut=True)
    for i, c in enumerate(e["cas"]):
        n_cas += 1
        ei = copy.deepcopy(e)
        ei["actif"] = i
        r = S.resultat(ei)
        cas_i = ei["cas"][i]
        site = ET.verifier(cas_i)
        note = NT.Calcul(ei, cas_i).res
        cle = lambda x: (x["statut"], x["taux_max"], (x.get("gouvernant") or {}).get("cordon"),  # noqa: E731
                         (x.get("gouvernant") or {}).get("position"), [(ch["nom"], ch["taux"]) for ch in x.get("chaines", [])])
        if cle(site) != cle(note):
            ecarts.append((nom, i, "calcul", cle(site)[:4], cle(note)[:4]))
        d0, k0 = DEBUTS[nom][i]
        p1 = O.norm(" ".join(tx[d0:d0 + k0]))
        b1 = O.norm(" ".join(brut[d0:d0 + k0]))
        # (13/12/2026 : la phrase de l'écran, écrite avec les unités de l'A3 — les moments en « kNm »)
        if O.norm(D.unites(SP.texte(cas_i, site, cas_i.get("nom") or ""))) not in b1:
            ecarts.append((nom, i, "phrase", SP.texte(cas_i, site, cas_i.get("nom") or "")[:80]))
        m_ = re.search(r'<article class="sdr-carte" data-statut="[^"]*" data-niveau="(\w+)">.*?<span class="sdr-taux"[^>]*>([^<]+)</span>', r["resultat"], re.S)
        v = (m_.group(1), O.norm(html.unescape(m_.group(2)))) if m_ else None
        if site.get("taux_max") is not None:
            if (v is None or v[0] != S.niveau_cas(site) or v[1] != O.norm(TX(site["taux_max"]))
                    or O.norm(f"{NT.STATUTS[site['statut']][0]} η max {TX(site['taux_max'])}") not in b1
                    or O.norm(CA.texte_point(cas_i, site))[1:] not in b1):
                ecarts.append((nom, i, "verdict", v, TX(site["taux_max"]), CA.texte_point(cas_i, site)[:60]))
        elif NT.STATUTS[site["statut"]][0] not in p1:
            ecarts.append((nom, i, "statut", site["statut"]))
        # chaque cordon : sa gorge et son taux, ceux de l'écran (le tableau des cordons : cordon, L déposée, Leff, a, passe, η)
        lignes = O.lignes_resultat(r["resultat"])
        par_nom = {S._maj(ch["nom"]): ch for ch in site["chaines"]}
        lectures = {x["libelle"] for x in S.comparaison(site)}
        for nom_l, piece, niv, txt in lignes:
            ch = par_nom.get(nom_l)
            if ch is not None:
                gorge = re.search(r"= (\d+(?:,\d+)?) mm", piece)
                m = re.search(re.escape(ch["nom"]) + r" [\d ,]+ [\d ,]+ (\d+(?:,\d+)?) (?:\d+|—) (\d+(?:,\d+)? %)", b1)
                if (txt != O.norm(TX(ch["taux"])) or not m or m.group(2) != txt
                        or (gorge and abs(nombre(m.group(1)) - nombre(gorge.group(1))) > 1e-9)):
                    ecarts.append((nom, i, nom_l, piece, txt, m and m.groups()))
            elif nom_l in ("Profilé soudé", "Tube soudé"):          # (établi compact : la ligne du profilé, sur la platine)
                if O.norm(piece.split(" · ")[0]).replace("x", "×") not in O.norm(b1):
                    ecarts.append((nom, i, "profilé", piece))
            elif nom_l in lectures:
                comparaisons += 1
            else:
                ecarts.append((nom, i, "ligne inconnue", nom_l, piece))
        # le transport en G et les nombres du point qui gouverne : les lignes du moteur (acier/soudures/developpement.py),
        # imprimées ; |q|, σ⊥, τ⊥, τ∥ du point qui gouverne de l'écran
        R_ = DV.resultat(cas_i, site, LN.charge_posee(cas_i))
        if R_.checks:
            for x in DV.lignes_transport(R_):
                if isinstance(x, D.Sub):
                    n_tr += 1
                    if O.norm(" ".join(y for y in D.colonnes(x) if y)) not in b1:
                        ecarts.append((nom, i, "transport", D.colonnes(x)))
            g = site["gouvernant"]
            for x in (g["q_n"], g["sigma_perp"], g["tau_perp"], g["tau_par"]):
                n_pt += 1
                if not O.present(D.resultat_a3(D.valeur("x", float(x))), b1):
                    ecarts.append((nom, i, "au point", x))
chk(f"parité : {n_cas} cas, {n_tr} lignes du transport, {n_pt} nombres du point qui gouverne — la page écrit la phrase, le verdict, "
    "le point et ses ex æquo, les gorges et les taux des cordons, le transport et les nombres du moteur de l'écran",
    not ecarts and n_cas >= 8 and n_pt >= 20, ecarts[:4])
chk(f"ce que la carte montre en plus : les lectures des autres méthodes ({comparaisons}) — la note les donne en information, au "
    "récapitulatif", comparaisons >= 3 * n_cas - 3, comparaisons)

# 3. l'identification
e = ETATS["trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES"]
# (09/11/2026) l'indice — et le projet, la partie, la date — ont UNE source : la note du site. Avant, le champ « Indice »
# de l'écran (« 0 » par défaut) passait devant : le PDF disait « indice 0 » sous une note « B » (relecture du 09/11).
# (NA4 4/7 — le test SUIT la note A3 : la garde porte le projet, la partie, la date et l'indice ; la page de chaque cas, son
#  bandeau : « Note de calcul · date · indice » et « chantier · nom », puis « cas — la phrase » ; avant, la feuille A4 : « … · cas
#  S1 · Note de calcul · … » et ses annexes)


def ecarts_infos(octets, e_):
    tx = O.pages(octets)
    out = []
    g = O.norm(tx[0]).replace(" ", "")
    for lab, val in (("PROJET", "Usine Nord"), ("PARTIE", "Assemblages soudés"), ("DATE", "01/02/2026"), ("INDICE", "B")):
        if (lab + val).replace(" ", "") not in g.replace(" ", "").replace(" ", "") and (" ".join(lab) + val).replace(" ", "") not in g:
            out.append(f"garde : {lab} {val} absent")
    for i, (c, (d0, k0)) in enumerate(zip(e_["cas"], par_cas(e_, octets)[0])):
        for j in range(d0, d0 + k0):
            if "01/02/2026 · indice B" not in O.norm(tx[j]):
                out.append(f"cas {i + 1}, page {j - d0 + 1} : « 01/02/2026 · indice B » absent de l'en-tête")
        if "Usine Nord · Assemblages soudés" not in O.norm(tx[d0]) or f"{c['nom']} — " not in O.norm(tx[d0]):
            out.append(f"cas {i + 1} : « chantier · nom » ou « {c['nom']} — » absent du bandeau")
    return out


ecarts = ecarts_infos(NOTES["trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES"], e)
chk("le chantier, le nom, l'indice et la date de la note du site sont sur la garde et dans le bandeau de chaque cas (l'identification "
    "de l'état, « 0 » par défaut, n'y est pas)", not ecarts and "indice 0" not in O.norm(" ".join(O.pages(NOTES[
        "trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES"]))), ecarts)
e6 = ETATS["tube C6 en pénétration partielle, identification saisie"]
t6 = O.norm(" ".join(O.pages(NOTES["tube C6 en pénétration partielle, identification saisie"])))
ecarts = ecarts_infos(NOTES["tube C6 en pénétration partielle, identification saisie"], e6)
chk("l'identification que porte l'état (un fichier Streamlit : « Hall B », « Portiques », indice C) ne s'imprime pas : "
    "celle de la note du site", not ecarts and "Hall B" not in t6 and "Portiques" not in t6 and "indice C" not in t6, ecarts)
chk("infos_du_cas : la note du site seule, avec la correspondance de la poutre",
    NC.infos_du_cas(S.NOTE, e6, e6["cas"][0], INFOS) == {"nom_projet": "Usine Nord", "partie": "Assemblages soudés", "indice": "B", "date": "01/02/2026"}
    and NC.infos_du_cas(S.NOTE, e, e["cas"][0], {"nom": "N"}) == {"nom_projet": "N", "partie": "Soudures", "indice": "A"},
    (NC.infos_du_cas(S.NOTE, e6, e6["cas"][0], INFOS), NC.infos_du_cas(S.NOTE, e, e["cas"][0], {"nom": "N"})))
donnees = S.resultat(copy.deepcopy(e6))["donnees"]
with open(os.path.join(RACINE, "docs", "site", "MODULES_SITE.md"), encoding="utf-8") as fh:
    modules_site = " ".join(fh.read().split())
phrase_ = 'id="sdr-phrase"' in donnees
chk("l'écran ne montre plus de champ d'identification (un seul composant, les trois formats)" + ("" if phrase_ else " : il dit d'où vient celle "
    "de la note PDF") + " ; l'écrit suit (MODULES_SITE.md)",
    'data-chemin="identification/' not in donnees and (phrase_ or f'title="{C.esc(NC.AIDE_IDENTIFICATION)}"' in donnees)
    and "L'INDICE a une seule source" in modules_site, donnees.count("identification"))

# 4. le routeur, les refus
r = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": e, "quoi": "note_pdf",
                                     "infos": {"nom": "Soudures : P1/P2", "chantier": "C"}})))
chk("le routeur rend la note en base 64 sous un nom de fichier sûr",
    r.get("ok") and r["fichier"]["nom"] == "Note de calcul - Soudures - P1-P2.pdf" and base64.b64decode(r["fichier"]["base64"])[:5] == b"%PDF-",
    r.get("erreur") or r["fichier"]["nom"])
r = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": e, "quoi": "autre"})))
chk("un autre fichier que la note est refusé avec un message", not r["ok"] and "inconnu" in r["erreur"], r)
vrai_ranger = NT.ranger


def ranger_qui_deborde(page, ouvrir, style=None):
    d, n = vrai_ranger(page, ouvrir, style)
    n.warnings.append("cadre 2, page 1 : 4 pt")
    return d, n


NT.ranger = ranger_qui_deborde
try:
    r1 = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": ETATS["neuve (console C3, Eurocode)"], "quoi": "note_pdf"})))
    r3 = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": e, "quoi": "note_pdf"})))
finally:
    NT.ranger = vrai_ranger
chk("une note qui déborde de sa mise en page est refusée, jamais tronquée (un cas, puis trois)",
    not r1["ok"] and not r3["ok"] and all("ne tient pas" in x["erreur"] and "4 pt" in x["erreur"] for x in (r1, r3))
    and "Poteau P1" in r3["erreur"], (r1.get("erreur"), r3.get("erreur")))

# 5. les mutations
vrai_doc = NT._document
NT._document = lambda etat, liste, infos, chemin: vrai_doc(etat, liste[:-1], infos, chemin)
try:
    mut = NC.pdf(S.NOTE, copy.deepcopy(e), INFOS)
finally:
    NT._document = vrai_doc
chk("mutation « un cas oublié » : le contrôle d'identité rougit", par_cas(e, mut)[1] != [])
vrai_infos = NC.infos_du_cas
NC.infos_du_cas = lambda gen, etat, cas, infos: {"indice": (infos or {}).get("indice")}
try:
    mut = NC.pdf(S.NOTE, copy.deepcopy(e), INFOS)
finally:
    NC.infos_du_cas = vrai_infos
chk("mutation « infos mal transmises » : le contrôle de l'identification rougit", ecarts_infos(mut, e) != [])


# l'option « sans les taux » de la note du site passe au générateur par le chemin du bouton (NA4 4/7 : infos_du_cas la
# perdait — la note des soudures, écrite sans les taux par son générateur, sortait AVEC eux par le site) ; le site ne
# l'offre pas encore à l'écran des soudures : le chemin est prêt
def pourcents(octets):
    return O.norm(" ".join(O.pages(octets))).count("%")


p_avec = pourcents(base64.b64decode(S.telecharger(copy.deepcopy(e), "note_pdf", INFOS)["base64"]))
p_sans = pourcents(base64.b64decode(S.telecharger(copy.deepcopy(e), "note_pdf", dict(INFOS, sans_taux=True))["base64"]))
chk(f"le chemin du bouton : avec les taux, {p_avec} « % » ; « sans les taux », aucun (croquis, cordons, propositions, "
    "récapitulatif compris)", p_avec > 0 and p_sans == 0, (p_avec, p_sans))
NC.infos_du_cas = lambda gen, etat, cas, infos: {k_: v_ for k_, v_ in vrai_infos(gen, etat, cas, infos).items() if k_ != "sans_taux"}
try:
    p_mut = pourcents(base64.b64decode(S.telecharger(copy.deepcopy(e), "note_pdf", dict(INFOS, sans_taux=True))["base64"]))
finally:
    NC.infos_du_cas = vrai_infos
chk(f"mutation « l'option perdue en route » (la correspondance d'avant) : {p_mut} « % », le contrôle rougit", p_mut > 0, p_mut)

# 6. comme dans le navigateur
e_nav = list(ETATS.values())
infos_nav = {"nom": "relevé", "chantier": "C", "indice": "B", "date": "01/01/2026"}
s = O.sonde("soudures", e_nav, infos_nav)
chk("navigateur : sans fontTools ni accélérateurs C, avec le Pillow factice et les polices du paquet, la note se fait",
    "erreur" not in s and s["fonttools"] is False and s["rl_accel"] is False and s["pil"].startswith(O.STUB), s.get("erreur") or s)
if "erreur" not in s:
    cpy = [O.pages(base64.b64decode(S.telecharger(copy.deepcopy(x), "note_pdf", infos_nav)["base64"])) for x in e_nav]
    chk("navigateur : le texte de chaque page est celui de la note faite en CPython", [O.pages(o) for o in s["sorties"]] == cpy)
    pol = sorted({p for o in s["sorties"] for p in O.polices(o)})
    noms_paquet = {f[:-4] for f in s["polices_paquet"]}
    chk(f"navigateur : les polices de la note sont celles du paquet (et Helvetica, police standard non embarquée) : {pol}",
        set(pol) <= noms_paquet | {"Helvetica"} and set(s["polices"]) <= set(s["polices_paquet"]), (pol, s["polices"]))
    chk("navigateur : numpy est déjà chargé par l'écran du module (avec_numpy) — la note ne l'ajoute pas", s["numpy_ecran"] is True)
    rel = O.releve_paquet(S, s)
    print(f"--   fichiers du dépôt chargés par la note, hors paquet du moteur et paquet de la poutre : {rel['hors']}")
    chk("navigateur : ces fichiers sont ceux que soudures.NOTE.fichiers déclare (le paquet de la note les reçoit)",
        set(rel["hors"]) <= set(rel["declares"]) and not rel["non_charges"], rel)
manque = O.paquet_integre(S)
if manque is None:
    print("--   paquet de la note : « soudures » n'est pas encore dans construire.NOTE_PDF — contrôle en attente de l'intégration")
else:
    chk("paquet de la note (note.zip) : il porte les fichiers que la note des soudures déclare", not manque, manque)

# ---------------------------------------------------------------- la bande 95–100 % sans les taux (étape 5, S3 point 11)
def _note_a(v_kn):
    """La console C3 sous V = ``v_kn`` : (son taux en %, sa note sans les taux, par le chemin du bouton)."""
    e_ = faire((["config"], "C3"), (["efforts", "V"], v_kn))
    return (S.resultat(e_)["resume"]["taux"],
            base64.b64decode(S.telecharger(copy.deepcopy(e_), "note_pdf", dict(INFOS, sans_taux=True))["base64"]))


(t_bande, o_bande), (t_bas, o_bas) = _note_a(95.3), _note_a(54.4)
chk(f"S3 point 11 : sans les taux, des cordons à {t_bande} % se disent et se colorent comme à {t_bas} % — ni « attention », ni une "
    "autre couleur de la pastille", 95 <= t_bande <= 100 and t_bas < 95 and not O.ecarts_bande(o_bande, o_bas),
    O.ecarts_bande(o_bande, o_bas))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
