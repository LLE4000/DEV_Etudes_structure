# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Soudures » sur le site (api_web/soudures.telecharger → api_web/note_cas.py), vérifiée en
Python ordinaire.

- TOUTE la note en un PDF : deux pages par cas, dans l'ordre de la liste ; le texte de chaque page (pdftotext) est
  celui de la note de ce cas faite SEULE par le générateur validé (acier/soudures/note.py), et la taille retenue est
  la sienne — ce qui lie les deux copies nommées de note_cas ;
- PARITÉ avec l'écran du site, cas par cas : le calcul que la note refait (``Calcul``) rend le statut, le taux, le
  point gouvernant et le taux de chaque cordon du moteur de l'écran ; le verdict, le taux de chaque cordon, la gorge,
  le profilé soudé, les efforts saisis, les efforts réduits au point de référence (même valeur, une décimale de moins
  dans la note) et les formules du point gouvernant (fenêtre du cordon gouvernant) s'écrivent dans les pages du cas.
  Plus AUCUN écart de verdict (03/12/2026, constats 4 et 5 du cahier) : l'écran et la note écrivent le même taux
  (``affichage.taux_texte``) et le même statut (celui du moteur, ``controles``) — avant, entre 85 et 95 %, l'écran disait
  « Conforme » et la note « CONFORME · ATTENTION » (le seuil 0,85 du moteur, retiré). Ce que l'écran montre EN PLUS, par
  construction de la note validée (« sans la comparaison des méthodes ») : les
  quatre lectures indicatives (EC3 simplifiée, ELS bureau, k Eurocode) et les formules au point le plus chargé des
  cordons qui ne gouvernent pas ;
- l'identification : TOUJOURS celle de la note du site (nom, chantier, indice, date), avec la correspondance de la note
  de la poutre ; celle que porte l'état (un fichier Streamlit) ne s'imprime pas, et l'écran ne la montre plus
  (09/11/2026 : avant, le champ « Indice » de l'écran, « 0 » par défaut, passait devant — « indice 0 » sous une note B) ;
- le routeur la rend en base 64, nommée d'après la note ; un autre fichier est refusé ; une note qui déborde est
  refusée, jamais tronquée ;
- MUTATIONS (chacune doit faire rougir un contrôle) : un cas oublié, des infos mal transmises, la page 2 sans l'échelle
  ni les points de la page 1, la taille imposée ;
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
    #  le chemin de l'écran)
    "neuve (console C3, Eurocode)": faire((["config"], "C3")),
    "trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES": faire(
        (["nom"], "Poteau P1"), (["config"], "C5"), (["params", "profil"], "IPE 300"), (["methode", "mode"], K.ELS),
        (["efforts", "My"], 40), (["efforts", "Vz"], 80), ("+", None), (["nom"], "Gousset"), (["config"], "C8"), (["efforts", "Vy"], 30),
        ("+", None), (["nom"], "Éclisse"), (["config"], "C1"), (["efforts", "N"], 400)),
    "tube C6 en pénétration partielle, identification saisie": faire(
        (["config"], "C6"), (["params", "jonction"], "partielle"), (["efforts", "N"], 100),
        (["identification", "projet"], "Hall B"), (["identification", "partie"], "Portiques"), (["identification", "indice"], "C")),
    "C2 pleine pénétration (NON CONFORME), puis C7 bout à bout et C4 plat": faire(
        (["config"], "C2"), (["params", "jonction"], "pleine"), (["efforts", "N"], 50), ("+", None), (["config"], "C7"),
        (["efforts", "N"], 200), ("+", None), (["config"], "C4"), (["efforts", "V"], 50)),
}
INFOS = {"nom": "Assemblages soudés", "chantier": "Usine Nord", "indice": "B", "date": "01/02/2026"}
TX = AF.taux_texte          # le taux écrit : la règle UNIQUE du module, à l'écran comme dans la note (avant : O.pct_note, « :.0f »)


def nombre(t: str) -> float:
    return float(t.replace("−", "-").replace(" ", "").replace(" ", "").replace(" ", "").replace(",", "."))


# 1. la note de toute la note : un PDF, les pages de chaque cas (sa feuille, ses annexes), chacune celle du cas seul
NOTES, OFFSETS = {}, {}
for nom, e in ETATS.items():
    f, octets, ks = O.note_et_tailles(S, e, INFOS)
    NOTES[nom] = octets
    n = len(e["cas"])
    # (07/12/2026, RS5 — le test SUIT la note « à la main » : une feuille par cas et ses annexes, une page de suite quand le
    #  tableau A1 de tous les points ne tient pas — avant, deux pages par cas)
    par_cas = [len(O.pages(NT.generer_note(e, c, NC.infos_du_cas(S.NOTE, e, c, INFOS)))) for c in e["cas"]]
    OFFSETS[nom] = [sum(par_cas[:i]) for i in range(n)]
    chk(f"{nom} : un PDF de {sum(par_cas)} pages ({n} cas, {' + '.join(map(str, par_cas))}), nommé d'après la note",
        octets[:5] == b"%PDF-" and len(O.pages(octets)) == sum(par_cas) and all(k >= 2 for k in par_cas)
        and f["nom"] == "Note de calcul - Assemblages soudés.pdf", (octets[:8], len(O.pages(octets)), f["nom"]))
    ecarts = O.controle_identite(S, e, INFOS, octets, ks)
    chk(f"{nom} : chaque page est celle du cas fait seul par le générateur, dans sa taille", not ecarts, ecarts[:3])
nok = [(nom, c["nom"]) for nom, e in ETATS.items() for c in e["cas"] if ET.verifier(c)["statut"] == ET.NOK]
chk(f"les états d'essai comptent des cas NON CONFORMES ({len(nok)}) et huit configurations différentes",
    len(nok) >= 2 and len({c["config"] for e in ETATS.values() for c in e["cas"]}) >= 7, nok)

# 2. la parité avec l'écran du site
# (07/12/2026, RS5 — le test SUIT la note « à la main » : la même PHRASE titre l'écran et la feuille (R2) ; le verdict de la
#  carte (son taux, son statut, le point et TOUS ses ex æquo) est celui de la pastille de la feuille ; chaque cordon y a la
#  gorge et le taux de l'écran ; le transport en G s'écrit mot pour mot comme dans « Pourquoi » ; les nombres du point qui
#  gouverne — q direct, q moment, q, |q|, σ⊥, τ⊥, τ∥ — sont ceux de « Pourquoi ». Avant : les lignes « Efforts — … » et
#  « au point de référence … » d'une note qui n'existe plus)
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
        p1, b1 = O.norm(tx[OFFSETS[nom][i]]), O.norm(brut[OFFSETS[nom][i]])
        # la phrase de l'écran titre la feuille (le texte « brut », dans l'ordre du dessin : une ligne repliée y reste d'un
        # tenant ; « -layout » entrelace les colonnes)
        if O.norm(SP.texte(cas_i, site, cas_i.get("nom") or "")) not in b1:
            ecarts.append((nom, i, "phrase", SP.texte(cas_i, site, cas_i.get("nom") or "")[:80]))
        # le verdict : la carte (son niveau, son taux) = la pastille de la feuille (son statut, son taux) ; le point et ses ex æquo
        m_ = re.search(r'<article class="sdr-carte" data-statut="[^"]*" data-niveau="(\w+)">.*?<span class="sdr-taux"[^>]*>([^<]+)</span>', r["resultat"], re.S)
        v = (m_.group(1), O.norm(html.unescape(m_.group(2)))) if m_ else None
        if site.get("taux_max") is not None:
            if (v is None or v[0] != S.niveau_cas(site) or v[1] != O.norm(TX(site["taux_max"]))
                    or O.norm(f"{NT.STATUTS[site['statut']][0]} {TX(site['taux_max'])}") not in b1
                    or O.norm(CA.texte_point(cas_i, site)) not in b1):
                ecarts.append((nom, i, "verdict", v, TX(site["taux_max"]), CA.texte_point(cas_i, site)[:60]))
        elif NT.STATUTS[site["statut"]][0] not in p1:
            ecarts.append((nom, i, "statut", site["statut"]))
        # chaque cordon : sa gorge et son taux, ceux de l'écran (le tableau 2 de la feuille : cordon, L déposée, Leff, a, passe, η)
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
        # le transport en G : la ligne de « Pourquoi », mot pour mot (une seule écriture, soudures_carte._produit)
        plat = O.norm(html.unescape(re.sub(r"<[^>]+>", "", r["resultat"])))
        for L in LN.transport(cas_i, site):
            if L.texte.startswith("M") and ",G = " in L.texte and " saisi" not in L.texte:
                n_tr += 1
                if O.norm(L.texte) not in b1 or O.norm(L.texte) not in plat:
                    ecarts.append((nom, i, "transport", L.texte[:80]))
        # au point qui gouverne : les nombres de « Pourquoi » (q direct, q moment, q, |q| ; σ⊥, τ⊥, τ∥)
        au = re.search(r'<b>Au point</b><div>(.*?)</div>', r["resultat"], re.S)
        go = re.search(r'<b>Gorge</b><div>(.*?)</div>', r["resultat"], re.S)
        if site.get("taux_max") is not None and au and go:
            nombres = re.findall(r"\([^()]*;[^()]*\)", O.norm(html.unescape(re.sub(r"<[^>]+>", "", au.group(1)))))[1:]
            nombres += re.findall(r"[+−]?\d[\d ]*,\d+", O.norm(html.unescape(re.sub(r"<[^>]+>", "", go.group(1)))))
            for x in nombres:
                n_pt += 1
                # (la carte écrit un vecteur à deux composantes quand la troisième est nulle ; la feuille écrit les trois du bloc
                #  dès qu'une d'elles compte — « (0,00 ; −157,89 ; 0,00) » : les deux premières, les mêmes)
                if not (O.present(x, b1) or (x.endswith(")") and O.norm(x[:-1]) + " ; " in b1)):
                    ecarts.append((nom, i, "au point", x))
chk(f"parité : {n_cas} cas, {n_tr} lignes du transport, {n_pt} nombres du point qui gouverne — la feuille écrit la phrase, le verdict, "
    "le point et ses ex æquo, les gorges et les taux des cordons, le transport et les nombres de l'écran", not ecarts and n_cas >= 8 and n_pt >= 40,
    ecarts[:4])
chk(f"ce que la carte montre en plus de la feuille : les lectures des autres méthodes ({comparaisons}) — l'annexe A3 de la note les donne",
    comparaisons >= 3 * n_cas - 3, comparaisons)

# 3. l'identification
e = ETATS["trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES"]
# (09/11/2026) l'indice — et le projet, la partie, la date — ont UNE source : la note du site. Avant, le champ « Indice »
# de l'écran (« 0 » par défaut) passait devant : le PDF disait « indice 0 » sous une note « B » (relecture du 09/11).
# (07/12/2026, RS5 — le test SUIT la feuille « à la main » : l'identification en tête, « Usine Nord · Assemblages soudés · Note de
#  calcul · date · indice », le nom du cas devant la phrase du titre ; avant, « … · cas S1 » à droite du titre)
# (07/12/2026, RS5 — le test SUIT : l'en-tête de chaque page dit aussi le cas, « … · cas S1 · Note de calcul · … » sur la feuille,
#  « … · cas S1 · annexes · … » sur les annexes — tests/test_note_identification.py retrouve la première page d'un cas ainsi)
attendu = lambda i, c: [f"Usine Nord · Assemblages soudés · cas {c['nom']} · Note de calcul · 01/02/2026 · indice B",  # noqa: E731
                        f"Usine Nord · Assemblages soudés · cas {c['nom']} · annexes · 01/02/2026 · indice B", f"{c['nom']} — "]
nb_p = lambda nom, e: [b - a for a, b in zip(OFFSETS[nom], OFFSETS[nom][1:] + [len(O.pages(NOTES[nom]))])]  # noqa: E731
ecarts = O.controle_infos(NOTES["trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES"], e, attendu,
                          nb_p("trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES", e))
chk("le chantier, le nom, l'indice et la date de la note du site sont dans l'en-tête de chaque cas (l'identification de "
    "l'état, « 0 » par défaut, n'y est pas)", not ecarts and "indice 0" not in O.norm(" ".join(O.pages(NOTES[
        "trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES"]))), ecarts)
e6 = ETATS["tube C6 en pénétration partielle, identification saisie"]
t6 = O.norm(" ".join(O.pages(NOTES["tube C6 en pénétration partielle, identification saisie"])))
ecarts = O.controle_infos(NOTES["tube C6 en pénétration partielle, identification saisie"], e6, attendu,
                          nb_p("tube C6 en pénétration partielle, identification saisie", e6))
chk("l'identification que porte l'état (un fichier Streamlit : « Hall B », « Portiques », indice C) ne s'imprime pas : "
    "celle de la note du site", not ecarts and "Hall B" not in t6 and "Portiques" not in t6 and "indice C" not in t6, ecarts)
chk("infos_du_cas : la note du site seule, avec la correspondance de la poutre",
    NC.infos_du_cas(S.NOTE, e6, e6["cas"][0], INFOS) == {"nom_projet": "Usine Nord", "partie": "Assemblages soudés", "indice": "B", "date": "01/02/2026"}
    and NC.infos_du_cas(S.NOTE, e, e["cas"][0], {"nom": "N"}) == {"nom_projet": "N", "partie": "Soudures", "indice": "A"},
    (NC.infos_du_cas(S.NOTE, e6, e6["cas"][0], INFOS), NC.infos_du_cas(S.NOTE, e, e["cas"][0], {"nom": "N"})))
donnees = S.resultat(copy.deepcopy(e6))["donnees"]
with open(os.path.join(RACINE, "docs", "site", "MODULES_SITE.md"), encoding="utf-8") as fh:
    modules_site = " ".join(fh.read().split())
# (07/12/2026, RS5 — le test SUIT la disposition « phrase » : sa rubrique « Note PDF et reprise » a disparu avec les autres
#  (spécification de l'écran § 2.5), et son ⓘ avec elle ; où le dire est l'affaire de la note PDF, partie suivante)
phrase_ = 'id="sdr-phrase"' in donnees
chk("l'écran ne montre plus de champ d'identification (un seul composant, les trois formats)" + ("" if phrase_ else " : il dit d'où vient celle "
    "de la note PDF") + " ; l'écrit suit (MODULES_SITE.md)",
    'data-chemin="identification/' not in donnees and (phrase_ or f'title="{C.esc(NC.AIDE_IDENTIFICATION)}"' in donnees)         # (au survol de ⓘ)
    and "L'INDICE a une seule source" in modules_site, donnees.count("identification"))

# 4. le routeur, les refus
r = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": e, "quoi": "note_pdf",
                                     "infos": {"nom": "Soudures : P1/P2", "chantier": "C"}})))
chk("le routeur rend la note en base 64 sous un nom de fichier sûr",
    r.get("ok") and r["fichier"]["nom"] == "Note de calcul - Soudures - P1-P2.pdf" and base64.b64decode(r["fichier"]["base64"])[:5] == b"%PDF-",
    r.get("erreur") or r["fichier"]["nom"])
r = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": e, "quoi": "autre"})))
chk("un autre fichier que la note est refusé avec un message", not r["ok"] and "inconnu" in r["erreur"], r)
vrai = NT._essai
NT._essai = lambda calc, doc_meta, k, chemin: vrai(calc, doc_meta, k, chemin) + ["page 2, colonne 22 : 4 pt"]
try:
    r1 = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": ETATS["neuve (console C3, Eurocode)"], "quoi": "note_pdf"})))
    r3 = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": e, "quoi": "note_pdf"})))
finally:
    NT._essai = vrai
chk("une note qui déborde encore en taille serrée est refusée, jamais tronquée (un cas, puis trois)",
    not r1["ok"] and not r3["ok"] and all("ne tient pas" in x["erreur"] and "4 pt" in x["erreur"] for x in (r1, r3))
    and "« Poteau P1 »" in r3["erreur"], (r1.get("erreur"), r3.get("erreur")))

vrai_pages = NC.pages
NC.pages = lambda *a: vrai_pages(*a) + ["page 2, colonne 300 : 2 pt"]
try:
    r3b = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": e, "quoi": "note_pdf"})))
finally:
    NC.pages = vrai_pages
chk("… et le débordement relevé en posant les pages d'un cas dans la note entière (second garde-fou) l'est aussi",
    not r3b["ok"] and "ne tient pas" in r3b["erreur"] and "2 pt" in r3b["erreur"], r3b.get("erreur"))

# 5. les mutations
vrai_pages = NC.pages
compte = []


def sans_dernier(NT_, gen, d, calc, doc_meta, k, reports=()):
    compte.append(1)
    return [] if len(compte) == 3 else vrai_pages(NT_, gen, d, calc, doc_meta, k, reports)


NC.pages = sans_dernier
try:
    mut = NC.pdf(S.NOTE, copy.deepcopy(e), INFOS)
finally:
    NC.pages = vrai_pages
chk("mutation « un cas oublié » : le contrôle d'identité rougit", O.controle_identite(S, e, INFOS, mut) != [])
vrai_infos = NC.infos_du_cas
NC.infos_du_cas = lambda gen, etat, cas, infos: {"indice": (infos or {}).get("indice")}
try:
    mut = NC.pdf(S.NOTE, copy.deepcopy(e), INFOS)
finally:
    NC.infos_du_cas = vrai_infos
chk("mutation « infos mal transmises » : le contrôle de l'identification rougit",
    O.controle_infos(mut, e, attendu, nb_p("trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES", e)) != [])
# (07/12/2026, RS5 — le test SUIT : le générateur pose lui-même les pages d'un cas (``mise_en_page``, ``poser``) — note_cas ne
#  copie plus sa boucle des tailles ni le corps de ``_essai`` ; les deux mutations de ces copies (« page 2 sans les points de
#  la page 1 », « toujours la taille serrée ») n'ont plus d'objet. À la place : une feuille posée sans ses annexes, et la
#  taille de la note entière qui ne serait pas celle du générateur)
vrai_poser = NT.poser
compte_p = []


def sans_annexes(d, calc, doc_meta, k, reports=()):
    compte_p.append(1)
    if len(compte_p) == 2:
        d.new_page(NT.A4L)
        return list(NT.Feuille(calc, doc_meta, k).construire(d))
    return vrai_poser(d, calc, doc_meta, k, reports)


NT.poser = sans_annexes
try:
    mut = NC.pdf(S.NOTE, copy.deepcopy(e), INFOS)
finally:
    NT.poser = vrai_poser
chk("mutation « une feuille posée sans ses annexes » : le contrôle d'identité rougit", O.controle_identite(S, e, INFOS, mut) != [])
vrai_mep = NT.mise_en_page
NT.mise_en_page = lambda calc, doc_meta, chemin: (NT.VARIANTES[-1][0], NT.VARIANTES[-1][1], (), [])
try:
    _, mut, ks = O.note_et_tailles(S, e, INFOS)
finally:
    NT.mise_en_page = vrai_mep
chk("la taille de chaque cas de la note entière est celle que le générateur choisit (``mise_en_page``, une seule source) : imposée "
    "« serrée », le relevé la voit", ks == [NT.VARIANTES[-1][0]] * len(e["cas"]), ks)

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

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
