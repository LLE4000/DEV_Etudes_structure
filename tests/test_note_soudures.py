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
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

import note_cas_outils as O  # noqa: E402
from acier.soudures import affichage as AF  # noqa: E402
from acier.soudures import criteres as K  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from acier.soudures import note_calcul as LN  # noqa: E402
from acier.soudures import developpement as DV  # noqa: E402
from acier.note_a3 import developpement as D  # noqa: E402
from api_web import soudures_carte as CA  # noqa: E402
from api_web import soudures_phrase as SP  # noqa: E402
from api_web import note_cas as NC  # noqa: E402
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


# 1. ce que les trois notes faites de cas ont en commun : la forme, l'identification, le routeur, les mutations, le navigateur
MULTI = "trois cas : IPE 300 sur platine (ELS), cordons libres C8, plats C1 NON CONFORMES"
NOTES, DEBUTS = O.controles(chk, S, ETATS, MULTI, INFOS, lambda e, c: D.unites(SP.texte(c, ET.verifier(c), c.get("nom") or "")))
nok = [(nom, c["nom"]) for nom, e in ETATS.items() for c in e["cas"] if ET.verifier(c)["statut"] == ET.NOK]
chk(f"les états d'essai comptent des cas NON CONFORMES ({len(nok)}) et huit configurations différentes",
    len(nok) >= 2 and len({c["config"] for e in ETATS.values() for c in e["cas"]}) >= 7, nok)

# 2. la parité avec l'écran du site
# (NA4 4/7 — le test SUIT la note A3 : la même PHRASE titre l'écran et la page (R2) ; le verdict de la carte (son taux, son
#  statut, le point et TOUS ses ex æquo) est celui du bandeau ; chaque cordon y a la gorge et le taux de l'écran ; les nombres
#  du point qui gouverne — |q|, σ⊥, τ⊥, τ∥ — sont ceux du moteur de l'écran, écrits comme toute valeur remplacée des notes A3
#  (quatre chiffres significatifs ; la carte en écrit deux décimales) ; chaque ligne du transport en G est imprimée)
# (02/01/2027 — le test SUIT « les données, puis les résolutions dans l'ordre » : la phrase de l'écran n'est plus le titre, chacun de ses
#  MOTS est une donnée du tableau sous le dessin, le premier au titre ; les lectures des autres méthodes restent à l'écran seul)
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
        tus = [m_ for m_ in SP.texte(cas_i, site, cas_i.get("nom") or "").removeprefix(f"{cas_i.get('nom')} — ").split(" · ")
               if O.norm(D.unites(m_)).removesuffix(f" {cas_i['config']}") not in b1]
        if tus:
            ecarts.append((nom, i, "phrase", tus))
        m_ = re.search(r'<article class="sdr-carte" data-statut="[^"]*" data-niveau="(\w+)">.*?<span class="sdr-taux"[^>]*>([^<]+)</span>', r["resultat"], re.S)
        v = (m_.group(1), O.norm(html.unescape(m_.group(2)))) if m_ else None
        if site.get("taux_max") is not None:
            if (v is None or v[0] != S.SR.niveau_cas(site) or v[1] != O.norm(TX(site["taux_max"]))
                    or O.norm(f"{NT.STATUTS[site['statut']][0]} η max {TX(site['taux_max'])}") not in b1
                    or O.norm(CA.texte_point(cas_i, site))[1:] not in b1):
                ecarts.append((nom, i, "verdict", v, TX(site["taux_max"]), CA.texte_point(cas_i, site)[:60]))
        elif NT.STATUTS[site["statut"]][0] not in p1:
            ecarts.append((nom, i, "statut", site["statut"]))
        # chaque cordon : sa gorge et son taux, ceux de l'écran (le tableau des cordons : cordon, L déposée, Leff, a, passe, η)
        lignes = O.lignes_resultat(r["resultat"])
        par_nom = {S.SM._maj(ch["nom"]): ch for ch in site["chaines"]}
        lectures = {x["libelle"] for x in S.SM.comparaison(site)}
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
autres = [(nom, i, x["libelle"]) for nom, e in ETATS.items() for i, c in enumerate(e["cas"]) for x in S.SM.comparaison(ET.verifier(c))
          if O.norm(x["libelle"]) + " " + O.norm(TX(x["taux"])) in O.norm(" ".join(O.pages(NOTES[nom])[DEBUTS[nom][i][0]:sum(DEBUTS[nom][i])]))]
chk(f"ce que la carte montre en plus : les lectures des autres méthodes ({comparaisons}) — la note ne les redit pas (02/01/2027 : un taux "
    "« en information » plus haut que celui qui décide se lisait comme un échec)", comparaisons >= 3 * n_cas - 3 and not autres, (comparaisons, autres[:3]))

# 3. l'identification : l'écran n'a plus ses champs
e = ETATS[MULTI]
donnees = S.resultat(copy.deepcopy(ETATS["tube C6 en pénétration partielle, identification saisie"]))["donnees"]
with open(os.path.join(RACINE, "docs", "site", "MODULES_SITE.md"), encoding="utf-8") as fh:
    modules_site = " ".join(fh.read().split())
chk("l'écran ne montre plus de champ d'identification (un seul composant, les trois formats) ; l'écrit suit (MODULES_SITE.md)",
    'data-chemin="identification/' not in donnees and "L'INDICE a une seule source" in modules_site, donnees.count("identification"))


# 4. l'option « sans les taux » de la note du site passe au générateur par le chemin du bouton (NA4 4/7 : la correspondance la
# perdait — la note des soudures, écrite sans les taux par son générateur, sortait AVEC eux par le site) ; le site ne
# l'offre pas encore à l'écran des soudures : le chemin est prêt
def pourcents(octets):
    return O.norm(" ".join(O.pages(octets))).count("%")


p_avec = pourcents(base64.b64decode(S.telecharger(copy.deepcopy(e), "note_pdf", INFOS)["base64"]))
p_sans = pourcents(base64.b64decode(S.telecharger(copy.deepcopy(e), "note_pdf", dict(INFOS, sans_taux=True))["base64"]))
chk(f"le chemin du bouton : avec les taux, {p_avec} « % » ; « sans les taux », aucun (croquis, cordons, propositions, "
    "récapitulatif compris)", p_avec > 0 and p_sans == 0, (p_avec, p_sans))
vrai_infos = NC.infos_du_document
with O.mutant(NC, "infos_du_document", lambda gen, etat, infos: {k_: v_ for k_, v_ in vrai_infos(gen, etat, infos).items() if k_ != "sans_taux"}):
    p_mut = pourcents(base64.b64decode(S.telecharger(copy.deepcopy(e), "note_pdf", dict(INFOS, sans_taux=True))["base64"]))
chk(f"mutation « l'option perdue en route » (la correspondance d'avant) : {p_mut} « % », le contrôle rougit", p_mut > 0, p_mut)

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
