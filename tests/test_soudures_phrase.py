# -*- coding: utf-8 -*-
"""LA PHRASE de l'écran des soudures (api_web/soudures_phrase.py, disposition « phrase ») : chaque MOT et le CHAMP qu'il
écrit ; la phrase de chaque cas de la recette (cahier de l'écran § 4, § 16).

  1. LA PHRASE DE LA RECETTE : chaque cas du cahier écrit sa phrase, mot pour mot.
  2. CHAQUE MOT A SON ÉDITEUR, rendu (caché) dans la même réponse ; la chaîne « Suivant › » ne nomme que des mots qui
     existent et commence où il faut (une tuile de plat : les dimensions ; un tube : le profilé, puis la gorge).
  3. CHAQUE CHAMP ÉCRIT CE QUE SON MOT LIT : le champ est pris DANS L'ÉDITEUR RENDU (son data-chemin), reçoit une valeur
     neuve par le chemin de l'écran (``modifier``), et le mot se réécrit avec elle.
  4. AUCUN CHAMP MORT : chaque champ de chaque éditeur reprend sa propre valeur sans refus ni changement de la phrase ;
     chaque choix offert est accepté par le moteur.
  5. LA NOTE NEUVE : pas de cas par défaut (décision § 18.2) — la feuille des préréglages, huit tuiles, « Pièce à
     choisir », une charge refusée tant que la pièce n'est pas choisie.
  6. UNE PHRASE, UNE SOURCE (R2) : la phrase est composée une fois (``soudures_phrase.mots``) ; le résumé de la note (le
     .stab, le titre de la note PDF de la partie suivante) porte la même.
  7. LA RELECTURE GARDE LA PORTION SOUDÉE : un état passé par le routeur (le calcul que le navigateur relance quand la
     toile change de taille, une note rouverte, un .stab relu) garde la portion d'un bord soudé en partie — la phrase, le
     dessin, et la longueur soudée après une nouvelle dimension.
  8. LA CARTE DIT CE QUE LE MOTEUR DEMANDE ET NOMME (07/12/2026) : la question du recouvrement d'un cordon long (§4.11,
     D8 de la relecture du moteur) et sa réponse, relue ; une fiche « à vérifier » jamais verte ; deux arcs opposés
     composés « arc 1 et son opposé · ±X » ; la notice de « Personnaliser ».
  9. LA RELECTURE DE L'ÉCRAN, CORRIGÉE (07/12/2026, RS5 partie 4) : la gorge saisie d'un tube ou d'un profilé est celle
     que le moteur calcule (le BLOQUANT : a 3 écrit, a 4 calculé) ; « par cordon » donne un champ par bord ; deux plats
     symétriques : « au total » et la charge d'un plat nommée par le moteur ; les arcs d'un tube (+ arc, n répartis, une
     gorge par arc, l'opposé gardé) ; les tournures de la phrase ; le demi arrondi vers le haut ; la note PDF (projection,
     |q|, réserves) ; le point nommé comme le moteur le nomme ; le moment de chaque cordon en G ; la main droite.

Chaque garantie rougit si on la retire (mutations à la fin).

Lancement : python3 tests/test_soudures_phrase.py (depuis la racine du dépôt).
"""
import copy
import html
import json
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import libres as LB  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import routeur as R  # noqa: E402
from api_web import soudures as S  # noqa: E402
from api_web import soudures_phrase as SP  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  ✓ " if cond else "  ✗ ") + nom + ("" if cond else f"  [{info}]"))


def mod(e, chemin, valeur):
    m = S.modifier(e, chemin.split("/") if isinstance(chemin, str) else chemin, valeur)
    if m and not isinstance(m, C.Info):
        raise AssertionError(f"{chemin} = {valeur!r} refusé : {m}")
    return e


def plat(x: str) -> str:
    x = re.sub(r"</?su[bp]>", "", x)                                        # (« V<sub>y</sub> » se lit « Vy » : lot DH, étape 5)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()


def editeurs(d: str) -> dict:
    return {m.group(1): m.group(2) for m in re.finditer(r'<section class="sdr-ed[^"]*" data-sd-ed="(\w+)"[^>]*>(.*?)</section>', d, re.S)}


def champs(h: str) -> list:
    out = []
    for m in re.finditer(r"<input [^>]*>", h):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', m.group(0)))
        if "data-chemin" in a and "data-sd-champ" in a:
            out.append((a["data-chemin"], a["data-sd-champ"], a.get("value", "")))
    return out


def choix(h: str) -> list:
    return [(c, v) for c, v, reste in re.findall(r'<button type="button"(?: class="on")? data-chemin="([^"]+)"(?: data-sorte="choix")? data-valeur="([^"]*)"([^>]*)>', h)
            if "disabled" not in reste]


def mot(d: str, cle: str) -> str:
    m = re.search(rf'<button[^>]*data-sd-mot="{cle}"[^>]*>(.*?)</button>', d, re.S)
    if not m:
        return ""
    h = re.sub(r'<span class="sdr-court"[^>]*>.*?</span>', "", m.group(1))
    h = re.sub(r'<span class="sdr-sous"[^>]*>⇄</span>', "", h)
    return plat(h)


def phrase_ecran(d: str) -> str:
    """La phrase telle que l'écran la montre au PC, sans le mot du cas (« S1 ▾ »)."""
    h = d[d.index('id="sdr-phrase"'):d.index('id="sdr-editeur"')]
    h = h[h.index(">") + 1:h.rindex("</div>")]
    h = re.sub(r'<button[^>]*data-sd-mot="cas"[^>]*>.*?</button>', "", h, flags=re.S)
    h = re.sub(r'<span class="sdr-court"[^>]*>.*?</span>', "", h, flags=re.S)
    h = re.sub(r'<span class="sdr-sous"[^>]*>⇄</span>', "", h)
    h = re.sub(r'<span class="sdr-sous"[^>]*>', " ", h)
    h = re.sub(r'<span class="sdr-sep"[^>]*>·</span>', " · ", h)
    return plat(re.sub(r"<[^>]+>", "", h))


def rendu(e):
    return S.resultat(copy.deepcopy(e))


# ------------------------------------------------------------------ les cas de la recette (les chemins de l'écran)
def recette():
    out = {}
    out["C du bureau"] = S.etat_bureau()
    out["dessus et dessous"] = mod(S.etat_bureau(), "bords/droite/actif", "0")
    e = S.etat_bureau()
    mod(e, "bords/haut/actif", "0")
    out["verticale seule"] = mod(e, "bords/bas/actif", "0")
    out["tout autour"] = mod(S.etat_bureau(), "bords/gauche/actif", "1")
    out["1 passe"] = mod(S.etat_bureau(), "passes", "continue")
    out["2 plats symétriques"] = mod(mod(S.etat_bureau(), "deux_plats/mode", "symetrie"), "efforts/Vy", "-65")
    out["2 plats, N refusé"] = mod(copy.deepcopy(out["2 plats symétriques"]), "efforts/N", "5")
    out["2 plats par plat"] = mod(mod(copy.deepcopy(out["2 plats, N refusé"]), "deux_plats/mode", "par_plat"), "plats/0/N", "5")
    out["montant CHS"] = S.etat_montant()
    out["montant, torseur en G"] = mod(mod(S.etat_montant(), "charge/enG", "1"), "efforts/MY", "1")
    out["montant incliné 30°"] = mod(mod(S.etat_montant(), "pose", "incline"), "pose/angle", "30")
    out["montant contre paroi"] = mod(S.etat_montant(), "pose", "paroi")
    out["un arc"] = mod(S.etat_montant(), "soudure", "arc")
    out["deux arcs opposés"] = mod(mod(mod(S.etat_montant(), "soudure", "arc"), "arcs/0/centre", "180"), "soudure", "deux")
    out["méthode simplifiée"] = mod(S.etat_bureau(), "methode/ec", "simplifiee")
    out["règle du bureau"] = mod(S.etat_bureau(), "methode/mode", "els")
    return out


PHRASES = {
    "C du bureau": "Plat sur âme soudé en C 150 / 200 / 150 · 3 passes · a 10 · Vy −32,5 kN à 260 du plat · EC3 directionnelle · S235",
    "dessus et dessous": "Plat sur âme soudé dessus et dessous 150 / 200 / 150 · a 10 · Vy −32,5 kN à 260 du plat · EC3 directionnelle · S235",
    "verticale seule": "Plat sur âme soudé verticale seule 150 / 200 / 150 · a 10 · Vy −32,5 kN à 260 du plat · EC3 directionnelle · S235",
    "tout autour": "Plat sur âme soudé tout autour 150 / 200 / 150 · 4 passes · a 10 · Vy −32,5 kN à 260 du plat · EC3 directionnelle · S235",
    "1 passe": "Plat sur âme soudé en C 150 / 200 / 150 · 1 passe · a 10 · Vy −32,5 kN à 260 du plat · EC3 directionnelle · S235",
    "2 plats symétriques": "2 plats sur âme, symétriques soudés en C 150 / 200 / 150 · 3 passes · a 10 · Vy −65 kN au total (−32,5 par plat) "
                           "à 260 du plat · EC3 directionnelle · S235",
    "2 plats, N refusé": "2 plats sur âme, symétriques soudés en C 150 / 200 / 150 · 3 passes · a 10 · Vy −65 · N +5 kN au total à 260 du plat "
                         "· EC3 directionnelle · S235",
    "2 plats par plat": "2 plats sur âme, efforts par plat soudés en C 150 / 200 / 150 · 3 passes · a 10 · Vy −32,5 · N +5 kN plat avant ; "
                        "Vy −32,5 kN plat arrière à 260 du plat · EC3 directionnelle · S235",
    "montant CHS": "Tube CHS 88,9×4 debout sur platine · soudé tout autour · a 4 · Fx +1 kN à 1 000 du pied · EC3 directionnelle · S235",
    "montant, torseur en G": "Tube CHS 88,9×4 debout sur platine · soudé tout autour · a 4 · Fx +1 kN · My +1 kN·m réduite en G · EC3 directionnelle "
                             "· S235",
    "montant incliné 30°": "Tube CHS 88,9×4 incliné 30° autour de Y · soudé tout autour · a 4 · Fx +1 kN à 1 000 du pied · EC3 directionnelle "
                           "· S235",
    "montant contre paroi": "Tube CHS 88,9×4 contre paroi · soudé tout autour · a 4 · Fx +1 kN à 1 000 du pied · EC3 directionnelle · S235",
    "un arc": "Tube CHS 88,9×4 debout sur platine · soudé 40 mm sur +Y · a 4 · Fx +1 kN à 1 000 du pied · EC3 directionnelle · S235",
    "deux arcs opposés": "Tube CHS 88,9×4 debout sur platine · soudé 2 × 40 mm opposés, sur ±X · a 4 · Fx +1 kN à 1 000 du pied "
                         "· EC3 directionnelle · S235",
    "méthode simplifiée": "Plat sur âme soudé en C 150 / 200 / 150 · 3 passes · a 10 · Vy −32,5 kN à 260 du plat · EC3 simplifiée · S235",
    "règle du bureau": "Plat sur âme soudé en C 150 / 200 / 150 · 3 passes · a 10 · Vy −32,5 kN à 260 du plat · Bureau k 100 (service) · S235",
}
CAS = recette()

# ====================================================================== 1 · la phrase de la recette
print("\n1 · la phrase de chaque cas de la recette, mot pour mot")
for nom, e in CAS.items():
    d = rendu(e)["donnees"]
    chk(f"{nom} : « {PHRASES[nom]} »", phrase_ecran(d) == PHRASES[nom], phrase_ecran(d))

# ====================================================================== 2 · chaque mot a son éditeur ; la chaîne
print("\n2 · chaque mot a son éditeur, rendu caché dans la même réponse ; la chaîne « Suivant › »")
for nom, e in CAS.items():
    d = rendu(e)["donnees"]
    eds = editeurs(d)
    mots = re.findall(r'data-sd-mot="(\w+)"', d[:d.index('id="sdr-editeur"')])
    bascules = set(re.findall(r'data-sd-mot="(\w+)"[^>]*data-sd-bascule', d))
    sans = [m for m in mots if m not in eds and m not in bascules]
    chk(f"{nom} : {len(mots)} mots, chacun son éditeur (ou une bascule)", mots and not sans, sans)
    chk(f"{nom} : les éditeurs sont rendus cachés (aucun ouvert par le serveur)", 'id="sdr-editeur"' in d and "sdr-ed on" not in d)
    ph = re.search(r'<div id="sdr-phrase"[^>]*data-sd-chaine="([^"]*)" data-sd-debut="([^"]*)"', d)
    chaine, debut = ph.group(1).split(), ph.group(2)
    chk(f"{nom} : la chaîne ({' '.join(chaine)}) ne nomme que des mots qui ont un éditeur, et commence par un d'eux",
        all(m in eds for m in chaine) and debut in chaine, (chaine, debut))
plat_c, tube = rendu(CAS["C du bureau"])["donnees"], rendu(CAS["montant CHS"])["donnees"]
chk("une tuile de plat ouvre les dimensions (data-sd-debut = dims)", 'data-sd-debut="dims"' in plat_c)
chk("un tube : le profilé d'abord, puis la gorge — la pose et la forme se touchent, la chaîne passe à côté (P6 en 8 gestes)",
    'data-sd-chaine="piece gorge charge position" data-sd-debut="piece"' in tube, re.search(r'data-sd-chaine="[^"]*"', tube).group(0))

# ====================================================================== 3 · chaque champ écrit ce que son mot lit
print("\n3 · chaque champ (pris dans l'éditeur rendu) écrit ce que son mot lit")
ESSAIS = [   # (cas, mot, champ, valeur neuve, ce que le mot doit écrire)
    ("C du bureau", "dims", "l_haut", "160", r"^160 / 200 / 150$"),
    ("C du bureau", "dims", "h", "220", r"^150 / 220 / 150$"),
    ("C du bureau", "dims", "l_bas", "140", r"^150 / 200 / 140$"),
    ("C du bureau", "gorge", "a", "8", r"^a 8$"),
    ("C du bureau", "charge", "V", "-40", r"^Vy −40 kN$"),
    ("C du bureau", "charge", "H", "5", r"Vx \+5"),
    ("C du bureau", "charge", "M", "2", r"Mz \+2"),
    ("C du bureau", "charge", "N", "3", r"N \+3"),
    ("C du bureau", "position", "e", "300", r"^à 300 du plat$"),
    ("C du bureau", "acier", "tA", "12", r"t .*12"),
    ("montant CHS", "gorge", "a", "5", r"^a 5$"),
    ("montant CHS", "charge", "Fx", "2", r"^Fx \+2 kN$"),
    ("montant CHS", "charge", "Fy", "3", r"Fy \+3"),
    ("montant CHS", "position", "z", "800", r"^à 800 du pied$"),
    ("montant CHS", "acier", "tA", "12", r"t 4 / 12"),
    ("2 plats par plat", "charge", "p1N", "4", r"N \+4 kN plat arrière"),
]
for nom, m, cle, v, attendu in ESSAIS:
    e = copy.deepcopy(CAS[nom])
    d = rendu(e)["donnees"]
    trouves = [c for c in champs(editeurs(d).get(m, "")) if c[1] == cle]
    if not trouves:
        chk(f"{nom} · mot {m} : le champ « {cle} » est dans son éditeur", False, [c[1] for c in champs(editeurs(d).get(m, ""))])
        continue
    chemin = html.unescape(trouves[0][0])
    msg = S.modifier(e, chemin.split("/"), v)
    d2 = rendu(e)["donnees"]
    lu = mot(d2 if m != "acier" else d2, m)
    chk(f"{nom} · mot {m} : le champ « {cle} » ({chemin}) = {v} → « {lu} »", (not msg or isinstance(msg, C.Info)) and re.search(attendu, lu), msg or lu)

# ====================================================================== 4 · aucun champ mort
print("\n4 · aucun champ mort : chaque champ reprend sa valeur, chaque choix est accepté")
for nom in ("C du bureau", "2 plats par plat", "montant CHS", "deux arcs opposés", "tout autour"):
    e0 = CAS[nom]
    d = rendu(e0)["donnees"]
    texte0 = rendu(e0)["resume"]["phrase"]
    refus, change = [], []
    n = 0
    for m, h in editeurs(d).items():
        for chemin, cle, v in champs(h):
            e = copy.deepcopy(e0)
            msg = S.modifier(e, html.unescape(chemin).split("/"), html.unescape(v))
            n += 1
            if msg and not isinstance(msg, C.Info):
                refus.append(f"{chemin}={v} : {msg}")
            elif rendu(e)["resume"]["phrase"] != texte0:
                change.append(chemin)
    chk(f"{nom} : {n} champs, chacun reprend sa propre valeur sans refus ni changement de la phrase", n and not refus and not change, refus[:3] + change[:3])
    refus, n = [], 0
    for m, h in editeurs(d).items():
        for chemin, v in choix(h):
            e = copy.deepcopy(e0)
            msg = S.modifier(e, html.unescape(chemin).split("/"), html.unescape(v))
            n += 1
            if msg and not isinstance(msg, C.Info):
                refus.append(f"{chemin}={v} : {msg}")
    chk(f"{nom} : {n} choix offerts, chacun accepté par le moteur", n and not refus, refus[:4])

# ====================================================================== 5 · la note neuve
print("\n5 · la note neuve : la feuille des préréglages, sans cas par défaut")
e = S.nouvel_etat()
r = rendu(e)
d = r["donnees"]
tuiles = re.findall(r'data-sd-tuile="(\w+)" data-chemin="prereglage" data-valeur="(\w+)"', d)
chk("note neuve : data-sd-neuf, la phrase « Où sont les cordons ? »", "data-sd-neuf" in d and "Où sont les cordons ?" in plat(d), plat(d)[:80])
chk("note neuve : huit tuiles (une ligne … Personnaliser), chacune écrit « prereglage »", len(tuiles) == 8 and all(a == b for a, b in tuiles), tuiles)
chk("note neuve : aucun cordon, aucune charge (pas de cas par défaut)", not e["cas"][0]["params"]["elements"] and not any(e["cas"][0]["efforts"].values()))
chk("note neuve : « Pièce à choisir », aucun taux", r["resume"]["statut"] == "Pièce à choisir" and r["resume"]["taux"] is None and "%" not in plat(r["resultat"]),
    r["resume"])
msg = S.modifier(copy.deepcopy(e), ["efforts", "Vy"], "-10")
chk("note neuve : une charge avant la pièce est refusée, avec son nom", msg and "Choisir d'abord" in msg, msg)
e2 = mod(S.nouvel_etat(), "prereglage", "c_gauche")
r2 = rendu(e2)
chk("une tuile posée sans charge : « charge ? », « Charge à poser », aucun taux", "charge ?" in mot(r2["donnees"], "charge") and r2["resume"]["statut"] == "Charge à poser"
    and r2["resume"]["taux"] is None, (mot(r2["donnees"], "charge"), r2["resume"]))

# ====================================================================== 6 · une phrase, une source
print("\n6 · une phrase, une source : le résumé (.stab) porte la phrase de l'écran")
for nom, e in CAS.items():
    r = rendu(e)
    dite = SP.texte(e["cas"][e["actif"]], ET.verifier(e["cas"][e["actif"]]), e["cas"][e["actif"]].get("nom") or "")
    chk(f"{nom} : résumé = écran = soudures_phrase.texte", r["resume"]["phrase"] == dite and plat(dite) == phrase_ecran(r["donnees"]),
        r["resume"]["phrase"])                                              # (les insécables d'un nombre et de son unité restent au résumé)

# ====================================================================== 7 · la relecture garde la portion soudée
# (04/12/2026, trouvé au navigateur, tablette paysage : la toile qui change de taille relance le calcul — la relecture de
#  l'état jetait « portion » et « arete » : le dessin devenait un trapèze, la phrase « dessous », et la dimension suivante
#  soudait l'arête ENTIÈRE, 100 mm au lieu de 40 — un défaut non conservatif)
print("\n7 · la relecture (calcul relancé, note rouverte, .stab relu) garde la portion soudée")


def relue(e):
    """L'état passé par le routeur, comme le navigateur le renvoie à chaque calcul (``normaliser`` puis ``resultat``)."""
    return json.loads(R.traiter(json.dumps({"module": "soudures", "action": "calculer", "etat": copy.deepcopy(e)})))


def bord_bas(e):
    return [x for x in e["cas"][e["actif"]]["params"]["elements"] if x.get("id") == "bas"][0]


E_PORTION = mod(mod(mod(S.nouvel_etat(), "prereglage", "ligne"), "efforts/Vy", "-10"), "bords/bas/longueur", "40")
avant = rendu(E_PORTION)
r = relue(E_PORTION)
chk("relue : la phrase dit toujours « 40 mm sur le bord bas »", "40 mm sur le bord bas" in phrase_ecran(r["donnees"]), phrase_ecran(r["donnees"]))
chk("relue : le dessin est celui d'avant (la pièce reste un rectangle, l'arête entière en tirets)", r["vues"][0]["svg"] == avant["vues"][0]["svg"])
e7 = mod(r["etat"], "dims/h", "250")
b7 = bord_bas(e7)
chk("relue puis h = 250 : la soudure reste de 40 mm (l'arête entière n'est pas soudée)",
    abs(math.hypot(b7["x2"] - b7["x1"], b7["y2"] - b7["y1"]) - 40.0) < 1e-9 and (b7.get("portion") or {}).get("longueur") == 40.0, b7)
for nom, e in dict(CAS, **{"portion de 40 mm": E_PORTION}).items():
    a, r = rendu(e), relue(e)
    chk(f"{nom} : relu par le routeur, la phrase, la carte et les dessins sont ceux d'avant", r.get("ok") and phrase_ecran(r["donnees"]) == phrase_ecran(a["donnees"])
        and r["resultat"] == a["resultat"] and [v["svg"] for v in r["vues"]] == [v["svg"] for v in a["vues"]], r.get("erreur") or phrase_ecran(r["donnees"]))
abime = copy.deepcopy(E_PORTION)
bord_bas(abime)["portion"] = {"longueur": -5}
chk("une portion illisible dans un fichier est refusée, avec son nom", not relue(abime).get("ok") and "portion" in str(relue(abime).get("erreur")),
    relue(abime).get("erreur"))

# ====================================================================== 8 · la carte : ce que le moteur demande, ce qu'il nomme (07/12/2026)
print("\n8 · la carte : la question du recouvrement (§4.11), les fiches « à vérifier », deux arcs opposés, « Personnaliser »")


def carte_de(e) -> str:
    return rendu(e)["resultat"]


# (a) un cordon libre plus long que 150·a : le moteur demande « recouvrement ? » (D8 de la relecture) ; la carte pose la
#     question, sa réponse s'écrit, le moteur la lit — « non » : la question tombe ; « oui » : βLw du plus long chemin
E_LONG = mod(S.nouvel_etat(), "prereglage", "perso")
S.SM._cas(E_LONG)["params"]["elements"] = [dict(LB.ELEMENT_SEGMENT, nom=n, x1=0.0, y1=y, x2=1200.0, y2=y, a=5.0, cote=c)
                                        for n, y, c in (("c1", 100.0, 1), ("c2", -100.0, -1))]
mod(E_LONG, "efforts/Vx", "300")
c_long = carte_de(E_LONG)
chk("cordons de 1 200 mm, a 5 : la carte pose la question (« Recouvrement » / « Pas de recouvrement »), le verdict n'est pas vert",
    'data-chemin="recouvrement" data-valeur="1"' in c_long and 'data-chemin="recouvrement" data-valeur="0"' in c_long
    and 'data-statut="a_verifier"' in c_long, plat(c_long)[:200])
e_non = mod(copy.deepcopy(E_LONG), "recouvrement", "0")
chk("« Pas de recouvrement » : False s'écrit, la note se relit (controler_cas l'accepte), la question tombe",
    S.SM._cas(e_non)["params"]["recouvrement"] is False and S.normaliser(copy.deepcopy(e_non)) is not None
    and 'data-chemin="recouvrement"' not in carte_de(e_non), S.SM._cas(e_non)["params"].get("recouvrement"))
e_oui = mod(copy.deepcopy(E_LONG), "recouvrement", "1")
r_oui = ET.verifier(S.SM._cas(e_oui))
# (24/12/2026, SOUD-05) la réponse seule s'écrit (« oui ») ; avant, {"L_j": 1200.0, "a": 5.0}, figés
chk("« Recouvrement » : « oui » s'écrit, le moteur lit la longueur et la gorge dans les cordons (L_j 1 200, a 5) — βLw,1 = 0,88 appliqué",
    S.SM._cas(e_oui)["params"]["recouvrement"] is True and abs(r_oui["beta_Lw"] - 0.88) < 1e-12
    and r_oui["gouvernant"]["joint_long"] == {"L_j": 1200.0, "a": 5.0}, (S.SM._cas(e_oui)["params"].get("recouvrement"), r_oui.get("beta_Lw")))
e_illisible = copy.deepcopy(e_non)
S.SM._cas(e_illisible)["params"]["recouvrement"] = "peut-être"
chk("une note qui dit « recouvrement : non » se relit ; une valeur illisible est refusée avec son nom",
    relue(e_non).get("ok") and relue(e_non)["etat"]["cas"][0]["params"]["recouvrement"] is False
    and not relue(e_illisible).get("ok") and "recouvrement" in str(relue(e_illisible).get("erreur")), relue(e_illisible).get("erreur"))
# (b) les fiches d'un verdict « à vérifier » : jamais de pastille verte (spécification § 12)
c_deux = carte_de(CAS["deux arcs opposés"])
fiches_bandes = re.findall(r'<template data-sd-fiche="(?:arc|point):[^"]*"><div class="sdr-fiche-t">[^<]*<span class="sdr-taux" data-bande="(\w)"', c_deux)
chk("deux arcs opposés (« À vérifier ») : les fiches des arcs et des points ont une pastille neutre, jamais verte",
    'data-statut="a_verifier"' in c_deux and fiches_bandes and set(fiches_bandes) == {"n"}, fiches_bandes)
# (c) deux points opposés sur un axe global, un arc et son opposé : composés « arc 1 et son opposé · ±X »
chk("deux arcs opposés : le point composé « arc 1 et son opposé · ±X »", "arc 1 et son opposé · ±X" in plat(c_deux), plat(c_deux)[:160])
# (d) « Personnaliser » : la notice dit les cordons repris et le taux, identique
e_p = copy.deepcopy(CAS["C du bureau"])
info = S.modifier(e_p, ["prereglage"], "perso")
chk("« Personnaliser » : « Personnalisé : 3 cordons repris, taux 19,8 % (identique) »", isinstance(info, C.Info) and str(info) == "Personnalisé : 3 cordons repris, taux 19,8 % (identique)", info)
# (e) une passe coupée en morceaux non contigus (un élément décoché au milieu d'une passe « continue ») : le moteur le dit
#     (``libres.c8``) ; la CARTE le dit (avant : seulement dans le volet replié des contrôles), le DESSIN nomme chaque morceau
#     (« passe … · 1/2 », « · 2/2 »), la NOTE le dit dans sa conclusion — et son croquis nomme les morceaux comme l'écran
from acier.soudures import note as NT  # noqa: E402


def passe_coupee():
    e = mod(mod(S.etat_bureau(), "passes", "continue"), "prereglage", "perso")
    m = S.modifier(e, ["params", "elements", "1", "actif"], False)
    if m and not isinstance(m, C.Info):
        raise AssertionError(m)
    return e


def texte_note(e) -> str:
    """Le texte de la note d'un cas (NA4 4/7, le test SUIT la note A3 : la garde, puis la page du cas)."""
    import pymupdf
    with pymupdf.open(stream=NT.generer_note(e, S.SM._cas(e), {}), filetype="pdf") as doc:
        return " ".join(" ".join(p.get_text() for p in doc).split())


E_COUPEE = passe_coupee()
r_coupee = rendu(E_COUPEE)
msg_c = [m for m in ET.verifier(S.SM._cas(E_COUPEE)).get("messages") or [] if "morceaux non contigus" in m]
svg_c = plat(r_coupee["vues"][0]["svg"])
noms_c = re.findall(r"passe [^·<]+ · \d/\d", svg_c)
chk("passe coupée (la verticale du C décochée) : le moteur le dit, la CARTE le dit (data-sd-morceaux), le DESSIN nomme les deux morceaux",
    len(msg_c) == 1 and "data-sd-morceaux" in r_coupee["resultat"] and "2 morceaux non contigus" in plat(r_coupee["resultat"])
    and "data-sd-morceau" in r_coupee["vues"][0]["svg"] and len(noms_c) == 2 and {x[-3:] for x in noms_c} == {"1/2", "2/2"}, (msg_c, noms_c))
t_coupee = texte_note(E_COUPEE)
chk("passe coupée : la NOTE le dit (conclusion) et son croquis nomme les morceaux comme l'écran",
    "2 morceaux non contigus" in t_coupee and all(x in t_coupee for x in noms_c), t_coupee[-400:])
chk("le C du bureau (passes séparées, rien de décoché) : ni avis ni nom de morceau — rien en trop",
    "data-sd-morceaux" not in carte_de(CAS["C du bureau"]) and "data-sd-morceau" not in rendu(CAS["C du bureau"])["vues"][0]["svg"])
# (f) deux plats : choisir « 2 plats symétriques » ou « par plat » ouvre aussitôt le mot charge (data-sd-suite="charge") — trois
#     gestes, le visé du § 0.2 (le harnais P5 compte les gestes dans le navigateur ; ici, le fil qui les fait)
ed_plat = editeurs(rendu(CAS["C du bureau"])["donnees"])
btn_dp = re.findall(r'<button[^>]*data-chemin="deux_plats/mode"[^>]*>', "".join(ed_plat.values()))
suites_dp = {re.search(r'data-valeur="(\w+)"', b).group(1): (re.search(r'data-sd-suite="(\w*)"', b) or [None, None])[1] for b in btn_dp}
chk("deux plats : « 2 plats symétriques » et « par plat » ouvrent le mot charge ; « 1 plat » suit la chaîne",
    suites_dp == {"un": None, "symetrie": "charge", "par_plat": "charge"}, suites_dp)


# ====================================================================== 9 · la relecture de l'écran, corrigée (07/12/2026)
print("\n9 · la relecture de l'écran (RS5, partie 4) : chaque constat corrigé")
from acier.soudures import note_calcul as NC  # noqa: E402
from acier.soudures import developpement as DV, note_a3_textes as TXA  # noqa: E402
from acier.note_a3 import developpement as DA  # noqa: E402
from acier.soudures import prereglages as PR  # noqa: E402


def calc(e):
    c = S.SM._cas(e)
    return c, ET.verifier(c)


def bloquant():
    """(le constat bloquant) la gorge saisie d'un tube, d'un arc et d'un profilé : celle que le moteur calcule."""
    c3, r3 = calc(S.etat_montant(a="3"))
    arc = mod(S.etat_montant(soudure="arc"), "arcs/0/a", "6")
    pf = S.nouvel_etat()
    for ch, v in (("prereglage", "profile"), ("a", "7"), ("efforts/FX", "1")):
        mod(pf, ch, v)
    gp = [float(x.replace(",", ".")) for x in re.findall(r'data-sd-gorge="[^"]*"[^>]*>a [^<]*<span[^>]*>([\d,]+) %', S.gorges_proposees(S.SM._cas(S.etat_montant()), "12"))]
    return {"a_elements": sorted({el["a"] for el in c3["params"]["elements"]}), "A_w": r3["proprietes"]["A_w"], "taux": r3["taux_texte"],
            "gorge": DA.colonnes(next(x for x in DV.lignes_gorge(DV.resultat(c3, r3)) if hasattr(x, "template"))),
            "phrase": SP.texte(c3, r3, "S1"),
            "arc": [el["a"] for el in S.SM._cas(arc)["params"]["elements"]], "profil": sorted({el["a"] for el in S.SM._cas(pf)["params"]["elements"]}),
            "gorges": gp}


B = bloquant()
chk("BLOQUANT · CHS 88,9×4, a 3 : le moteur calcule a 3 (A_w = 3 × 279,29 = 837,9 mm², 20,9 % ; avant : a 4, 1 117 mm², 15,6 %)",
    B["a_elements"] == [3.0] and abs(B["A_w"] - 837.87) < 0.05 and B["taux"] == "20,9 %", B)
# (NA4 4/7 : la note est au gabarit A3 — sa gorge se lit sous σ⊥, « … /3 », au chapitre des contraintes ; NA4 7/7, suit la
# note : la projection est écrite depuis q et le repère du cordon, « σ⊥ = (qX·nX + qY·nY + qZ·nZ)/a »)
chk("BLOQUANT · la note PDF écrit la gorge calculée (« σ⊥ = (qX·nX + qY·nY + qZ·nZ)/a = (…)/3 »), la phrase « a 3 »",
    B["gorge"][0].startswith("σ⊥ = (q") and B["gorge"][0].endswith(")/a") and B["gorge"][1].endswith("/3")
    and " · a 3 · " in B["phrase"], (B["gorge"], B["phrase"]))
chk("BLOQUANT · la gorge d'un arc (arcs/0/a = 6) et celle d'un profilé (a 7) : celles du calcul", B["arc"] == [6.0] and B["profil"] == [7.0],
    (B["arc"], B["profil"]))
chk("BLOQUANT · les gorges proposées d'un tube, chacune recalculée : le taux décroît strictement de a 3 à a 12 (avant : 15,6 % partout)",
    len(B["gorges"]) == 8 and all(x > y for x, y in zip(B["gorges"], B["gorges"][1:])), B["gorges"])
# (b) « par cordon » : un champ par bord soudé ; une gorge différente se calcule
e_pc = mod(S.etat_bureau(), "gorge/mode", "par_cordon")
ed_pc = editeurs(rendu(e_pc)["donnees"])["gorge"]
e_pc8 = mod(copy.deepcopy(e_pc), "bords/droite/a", "8")
c8_, r8_ = calc(e_pc8)
chk("« par cordon » : trois champs a haut / a droit / a bas, « par cordon » allumé ; a droit 8 → « a 10 / 8 / 10 », 20,2 %",
    [c for c, _k, _v in champs(ed_pc) if c.startswith("bords/")] == ["bords/haut/a", "bords/droite/a", "bords/bas/a"]
    and 'class="on" data-chemin="gorge/mode" data-sorte="choix" data-valeur="par_cordon"' in ed_pc
    and mot(rendu(e_pc8)["donnees"], "gorge") == "a 10 / 8 / 10" and r8_["taux_texte"] == "20,2 %",
    (champs(ed_pc), mot(rendu(e_pc8)["donnees"], "gorge"), r8_["taux_texte"]))
# (c) deux plats symétriques : la charge du groupe, « au total » ; celle d'un plat, nommée par le moteur
e_dp = mod(S.etat_bureau(), "deux_plats/mode", "symetrie")
ed_dp = editeurs(rendu(e_dp)["donnees"])["charge"]
chk("deux plats symétriques : le champ dit « Vy au total » et, dessous, « par plat (½) : Vy −16,25 kN » (le ½ du moteur)",
    'aria-label="Vy au total (kN)"' in ed_dp and "par plat (½) : Vy −16,25 kN" in plat(ed_dp), plat(ed_dp)[:200])
# (d) les arcs d'un tube : + arc (au clavier), n répartis, une gorge par arc, l'opposé gardé, le focus sur « centré à »
e_plus = mod(S.etat_montant(soudure="arc"), "arcs/+", "1")
d_plus = S.SM._cas(e_plus)["params"]["prereglage"]["dims"]["arcs"]
e_rep = mod(S.etat_montant(soudure="arc"), "soudure", "repartis")
e_rep4 = mod(copy.deepcopy(e_rep), "arcs/n", "4")
e_ga = mod(mod(copy.deepcopy(e_plus), "gorge/mode", "par_cordon"), "arcs/1/a", "6")
ed_ga = editeurs(rendu(e_ga)["donnees"])["gorge"]
e_op = mod(S.etat_montant(soudure="deux"), "arcs/+", "1")
ed_forme = editeurs(rendu(S.etat_montant(soudure="arc"))["donnees"])["forme"]
chk("« + arc » : un arc comme le premier, au milieu de la plus grande partie libre (270°, en face de l'arc de 90°)",
    len(d_plus) == 2 and d_plus[1]["centre"] == 270.0 and d_plus[1]["longueur"] == 40.0, d_plus)
chk("« n répartis » : « 3 × 40 mm répartis » ; nombre 4 → « 4 × 40 mm répartis », à 90°",
    mot(rendu(e_rep)["donnees"], "forme") == "3 × 40 mm répartis" and mot(rendu(e_rep4)["donnees"], "forme") == "4 × 40 mm répartis"
    and [a["centre"] for a in S.SM._cas(e_rep4)["params"]["prereglage"]["dims"]["arcs"]] == [90.0, 180.0, 270.0, 0.0],
    (mot(rendu(e_rep)["donnees"], "forme"), mot(rendu(e_rep4)["donnees"], "forme")))
chk("une gorge par arc : deux champs « a arc 1 / a arc 2 », « a 4 / 6 » dans la phrase, a 4 et a 6 calculés",
    [c for c, _k, _v in champs(ed_ga)] == ["arcs/0/a", "arcs/1/a"] and mot(rendu(e_ga)["donnees"], "gorge") == "a 4 / 6"
    and [el["a"] for el in S.SM._cas(e_ga)["params"]["elements"]] == [4.0, 6.0], (champs(ed_ga), mot(rendu(e_ga)["donnees"], "gorge")))
chk("« × 2 opposés » puis « + arc » : l'opposé reste soudé (trois arcs ; avant, il disparaissait)",
    len([el for el in S.SM._cas(e_op)["params"]["elements"] if LB.est_actif(el)]) == 3, S.SM._cas(e_op)["params"]["prereglage"]["dims"])
chk("« un arc », « × 2 opposés » rouvrent le mot forme sur « centré à » (40 mm à 45° : forme, un arc, 45 — trois gestes)",
    'data-valeur="arc" data-sd-suite="forme:ang0"' in ed_forme and 'data-valeur="deux" data-sd-suite="forme:ang0"' in ed_forme)
# (e) les tournures de la phrase (elle titre aussi la note PDF)
ph = {
    "arc à 45°": SP.texte(*calc(mod(S.etat_montant(soudure="arc"), "arcs/0/centre", "45"))[::-1][::-1], "S1"),
    "deux à 45°": SP.texte(*calc(mod(S.etat_montant(soudure="deux"), "arcs/0/centre", "45")), "S1"),
}
e_tn = mod(S.nouvel_etat(), "prereglage", "cercle")
ph["tube sans charge"] = phrase_ecran(rendu(e_tn)["donnees"])
e_cs = S.nouvel_etat()
for ch, v in (("prereglage", "c_gauche"), ("efforts/Vy", "-50"), ("efforts/Mz", "5"), ("position/e", "-50")):
    mod(e_cs, ch, v)
ph["R dans le plat"] = SP.texte(*calc(e_cs), "S1")
ph["par plat, court"] = SP.texte(*calc(CAS["2 plats par plat"]), "S1", court=True)
chk("phrase : « 40 mm à 45° » (avant « sur à 45° »)", "soudé 40 mm à 45° · a 4" in ph["arc à 45°"], ph["arc à 45°"])
chk("phrase : deux arcs opposés hors axe « à 45° et 225° » (avant « sur à 45° », le second tu)", "2 × 40 mm opposés, à 45° et 225°" in ph["deux à 45°"], ph["deux à 45°"])
chk("phrase : un tube sans charge dit « charge ? hauteur ? » (avant « à 0 du pied »)", "charge ? hauteur ?" in ph["tube sans charge"], ph["tube sans charge"])
chk("phrase : R dans le plat (le C synthétique) « à 50 dans le plat » (avant « à −50 du plat »)", "à 50 dans le plat" in ph["R dans le plat"], ph["R dans le plat"])
chk("phrase courte : deux plats « par plat » s'écrit « 2 plats soudés en C » (avant « 2 plats, par plat soudés »)",
    ph["par plat, court"].startswith("2 plats soudés en C"), ph["par plat, court"])
# (f) le demi arrondi vers le haut : Mz,G = 32,5 × 0,335 = 10,8875 kN·m s'écrit +10,888 (comme le cahier)
carte_dd = plat(rendu(CAS["dessus et dessous"])["resultat"])
chk("« dessus et dessous » : Mz,G +10,888 kN·m (10,8875 arrondi vers le haut ; avant +10,887)", "Mz,G +10,888 kN·m" in carte_dd,
    re.findall(r"Mz,G[^·]{0,20}", carte_dd)[:2])
# (g) la note PDF : projection en mots, |q|, une réserve dite une fois
# (NA4 4/7 : la note est au gabarit A3 — ses lignes sont celles que le moteur écrit, developpement.py ; la conclusion,
# note_a3_textes.conclusion_donnees)
c_b, r_b = calc(CAS["C du bureau"])
R_b = DV.resultat(c_b, r_b)
proj = [DA.colonnes(x) for x in DV.lignes_gorge(R_b) if hasattr(x, "template")]     # (NA4 7/7 : la ligne du repère est un texte)
flux = [DA.colonnes(x) for x in DV.lignes_flux(R_b) if hasattr(x, "template")]       # (02/01/2027 : « Nuls : … » est un texte)
c_av, r_av = calc(mod(S.etat_montant(soudure="deux"), "arcs/0/centre", "0"))
R_av = DV.resultat(c_av, r_av, NC.charge_posee(c_av))
concl = [t for t, _r in TXA.conclusion_donnees(R_av, False).reserves]
# (NA4 7/7, suit la note : la projection écrite depuis q et le repère du cordon, « σ⊥ = (qx·nx + qy·ny + qz·nz)/a »)
chk("note, contraintes dans le plan de gorge : « σ⊥ = (qx·nx + qy·ny + qz·nz)/a … » et n, t, e dits une fois en mots — plus de « n_t », "
    "« e_a »",
    proj[0][0] == "σ⊥ = (qx·nx + qy·ny + qz·nz)/a" and not any("_" in g for g, _m, _r in proj)
    and DV.ou_gorge(R_b).startswith("n ⊥ plan de gorge"), (DV.ou_gorge(R_b), proj))
chk("note, force par mm : « |q| = √(qx² + qy²) = … = 460,3 N/mm » (le nom de la carte ; avant |f|) — |f| seulement d'un joint long",
    any(g.startswith("|q| = √(") and r == "= 460,3 N/mm" for g, _m, r in flux) and not any(g.startswith("|f|") for g, _m, _r in flux), flux[-2:])
chk("note, conclusion d'un cas « à vérifier » : la réserve une fois, sa référence une fois",
    any(x.startswith("Soudure partielle sur tube : détail à vérifier (EN 1993-1-8") for x in concl)
    and not any(x.count("§4.3.2.2") > 1 or x.lower().count("à vérifier") > 1 for x in concl), concl)
# (h) le point gouvernant nommé comme le moteur le nomme : la bulle, la note, le résumé du .stab
r_bur = rendu(CAS["C du bureau"])
chk("le résumé (.stab, accueil) et la bulle du point nomment « haut, gauche, bout libre » (critiques[].nom du moteur)",
    r_bur["resume"]["gouvernant"] == "S1 · haut, gauche, bout libre"
    and re.search(r'data-sd-fiche="point:0"><div class="sdr-fiche-t">haut, gauche, bout libre \(270,0 ; 100,0\)', r_bur["resultat"]),
    r_bur["resume"]["gouvernant"])
# (i) le moment de chaque cordon en G (cahier § 3) et la main droite repliée
mg = re.findall(r"M en G</span><b>(.*?)</b>", r_bur["resultat"])
chk("la fiche de chaque cordon donne son moment en G : haut +5,005, verticale +1,874, bas +5,005 (somme 11,885 = Mz,G)",
    [re.sub(r"<[^>]+>", "", x) for x in mg] == ["Mz +5,005 kN·m", "Mz +1,874 kN·m", "Mz +5,005 kN·m"], mg)
chk("« Pourquoi » : la règle de la main droite, repliée (cahier § 3)", 'data-sd-pli="main_droite"' in r_bur["resultat"]
    and "Pouce selon +z" in plat(r_bur["resultat"]))
chk("« Pourquoi » d'un préréglage : plus de repli « le calcul écrit comme à la main » (il redisait les lignes, autrement arrondies)",
    'data-sd-pli="detail"' not in r_bur["resultat"])
# (j) l'orientation libre (cahier § 3) : l'axe du joint en X, Y, Z ; le moteur en fait la base — les poses nommées en sont des cas


def libre(axe):
    e = mod(S.etat_montant(), "pose", "perso")
    for n, v in zip("XYZ", axe):
        mod(e, f"pose/axe/{n}", str(v))
    return e


OL = {k: calc(libre(v))[1]["taux_max"] for k, v in (("debout", (0, 0, 1)), ("paroi", (1, 0, 0)), ("sous_face", (0, 0, -1)))}
ON = {k: calc(mod(S.etat_montant(), "pose", k))[1]["taux_max"] for k in ("debout", "paroi", "sous_face")}
e_ol = libre((1, 0, 1))
chk("orientation libre : axe Z, X, −Z → les mêmes taux que debout, contre paroi, sous une platine (au bit près)",
    all(OL[k] == ON[k] for k in OL), (OL, ON))
chk("orientation libre : la phrase dit l'axe (« orientation libre, axe (1 ; 0 ; 1) »), l'éditeur ses trois composantes ; un axe nul est refusé",
    "orientation libre, axe (1 ; 0 ; 1)" in phrase_ecran(rendu(e_ol)["donnees"])
    and [c for c, _k, _v in champs(editeurs(rendu(e_ol)["donnees"])["pose"])] == ["pose/axe/X", "pose/axe/Y", "pose/axe/Z"]
    and "nul" in str(S.modifier(libre((0, 0, 1)), ["pose", "axe", "Z"], "0")), phrase_ecran(rendu(e_ol)["donnees"]))

# ====================================================================== mutations
print("\nMUTATIONS (chaque garantie rougit quand on casse ce qu'elle surveille)")
vrai_champ = SP.champ


def champ_croise(chemin, k, *a, **kw):           # le champ « l_haut » qui écrirait « l_bas »
    return vrai_champ("dims/l_bas" if chemin == "dims/l_haut" else chemin, k, *a, **kw)


SP.champ = champ_croise
try:
    e = copy.deepcopy(CAS["C du bureau"])
    ch = [c for c in champs(editeurs(rendu(e)["donnees"])["dims"]) if c[1] == "l_haut"][0][0]
    mod(e, ch, "160")
    chk("mutation : un champ qui écrit ailleurs que son mot → le contrôle 3 le voit", mot(rendu(e)["donnees"], "dims") != "160 / 200 / 150", mot(rendu(e)["donnees"], "dims"))
finally:
    SP.champ = vrai_champ
vrai_texte = SP.texte
SP.texte = lambda *a, **k: vrai_texte(*a, **k) + " (copie)"            # une seconde composition du résumé
try:
    r = rendu(CAS["C du bureau"])
    chk("mutation : un résumé composé à part → le contrôle 6 le voit", r["resume"]["phrase"] != phrase_ecran(r["donnees"]))
finally:
    SP.texte = vrai_texte
vrai_neuf = S.nouvel_etat
S.nouvel_etat = lambda: S._etat_demo("C3")                                 # la console C3 d'avant, par défaut
try:
    e = S.nouvel_etat()
    chk("mutation : une note neuve avec un cas par défaut → le contrôle 5 le voit", any(e["cas"][0]["efforts"].values()) or e["cas"][0]["config"] != "C8")
finally:
    S.nouvel_etat = vrai_neuf
vraies_cles = LB.CLES_V2
LB.CLES_V2 = tuple(k for k in vraies_cles if k not in ("portion", "arete"))   # la relecture d'avant le 04/12/2026
try:
    r = relue(E_PORTION)
    b = bord_bas(mod(r["etat"], "dims/h", "250"))
    chk("mutation : la relecture qui jette la portion → le contrôle 7 rougit (phrase, dessin, et 100 mm soudés au lieu de 40)",
        "40 mm sur le bord bas" not in phrase_ecran(r["donnees"]) and r["vues"][0]["svg"] != avant["vues"][0]["svg"]
        and abs(math.hypot(b["x2"] - b["x1"], b["y2"] - b["y1"]) - 100.0) < 1e-9)
finally:
    LB.CLES_V2 = vraies_cles
from api_web import soudures_carte as SCT  # noqa: E402
vrai_ctl = S.controler_cas


def ctl_ancien(cas):                 # (avant le 07/12/2026) « recouvrement : False » refusé à la relecture
    if (cas.get("params") or {}).get("recouvrement") is False:
        raise ValueError(f"{cas.get('nom')} : recouvrement False : L_j et a positifs (mm) attendus")
    return vrai_ctl(cas)


S.controler_cas = ctl_ancien
try:
    chk("mutation : « recouvrement : non » refusé à la relecture → le contrôle 8 (a) le voit", not relue(e_non).get("ok"), relue(e_non).get("erreur"))
finally:
    S.controler_cas = vrai_ctl
vraies_fiches = SCT.fiches
SCT.fiches = lambda cas, res, st: vraies_fiches(cas, res, "conforme" if st == "a_verifier" else st)     # la pastille d'avant
try:
    b_ = set(re.findall(r'<template data-sd-fiche="(?:arc|point):[^"]*"><div class="sdr-fiche-t">[^<]*<span class="sdr-taux" data-bande="(\w)"', carte_de(CAS["deux arcs opposés"])))
    chk("mutation : une fiche verte sous une carte « à vérifier » → le contrôle 8 (b) le voit", b_ != {"n"}, b_)
finally:
    SCT.fiches = vraies_fiches
vrai_nom = SCT.nom_point
SCT.nom_point = lambda cas, res, c: dict(vrai_nom(cas, res, c), ou="θ")          # deux points opposés que l'écran ne reconnaît plus
try:
    chk("mutation : deux arcs opposés non composés → le contrôle 8 (c) le voit", "arc 1 et son opposé · ±X" not in plat(carte_de(CAS["deux arcs opposés"])))
finally:
    SCT.nom_point = vrai_nom

vrai_verifier = ET.verifier
ET.verifier = lambda cas, *a, **k: (lambda r: dict(r, messages=[m for m in r.get("messages") or [] if "morceaux" not in m]))(vrai_verifier(cas, *a, **k))
try:
    chk("mutation : l'avis des morceaux absent de la carte (comme avant : seulement dans le volet replié) → le contrôle 8 (e) le voit",
        "data-sd-morceaux" not in rendu(E_COUPEE)["resultat"])
finally:
    ET.verifier = vrai_verifier
from acier.soudures import scene as SCN  # noqa: E402
vrais_morceaux = SCN._morceaux
SCN._morceaux = lambda sc, res: []                                       # le dessin d'avant : les morceaux sans nom
try:
    chk("mutation : les morceaux non nommés sur le dessin → le contrôle 8 (e) le voit",
        not re.findall(r"passe [^·<]+ · \d/\d", plat(rendu(E_COUPEE)["vues"][0]["svg"])) and not all(x in texte_note(E_COUPEE) for x in noms_c))
finally:
    SCN._morceaux = vrais_morceaux
vrais_editeurs = SP.editeurs
SP.editeurs = lambda *a, **k: re.sub(r' data-sd-suite="charge"', "", vrais_editeurs(*a, **k))     # quatre gestes, comme avant
try:
    ed = editeurs(rendu(CAS["C du bureau"])["donnees"])
    chk("mutation : le choix des deux plats sans suite → le contrôle 8 (f) le voit", 'data-sd-suite="charge"' not in "".join(ed.values()))
finally:
    SP.editeurs = vrais_editeurs


# (9) la relecture de l'écran : chaque correction retirée, son contrôle rougit
vrai_etat_tube = PR.ETAT_BORD_TUBE
PR.ETAT_BORD_TUBE = PR.ETAT_BORD                              # la gorge reprise de l'ancien élément (le bloquant)
try:
    Bm = bloquant()
    chk("mutation : la gorge du tube reprise de l'ancien élément → le contrôle 9 (bloquant) le voit (a 4 calculé, gorges toutes égales)",
        Bm["a_elements"] != [3.0] and len(set(Bm["gorges"])) == 1, Bm)
finally:
    PR.ETAT_BORD_TUBE = vrai_etat_tube
vrais_eds_plat = SP._editeurs_plat
SP._editeurs_plat = lambda cas, res: vrais_eds_plat(dict(cas, ecran={k: v for k, v in (cas.get("ecran") or {}).items() if k != "gorge"}), res)
try:
    chk("mutation : « par cordon » sans effet (l'unicité lue sur les seules gorges) → le contrôle 9 (b) le voit",
        "bords/droite/a" not in editeurs(rendu(e_pc)["donnees"])["gorge"])
finally:
    SP._editeurs_plat = vrais_eds_plat
vrai_bloc = SP._bloc_plan
SP._bloc_plan = lambda pfx, e, k="", total=False: vrai_bloc(pfx, e, k)
try:
    chk("mutation : le champ des deux plats sans « au total » → le contrôle 9 (c) le voit", 'aria-label="Vy au total (kN)"' not in editeurs(rendu(e_dp)["donnees"])["charge"])
finally:
    SP._bloc_plan = vrai_bloc
vrais_poses = S.SE._arcs_poses
S.SE._arcs_poses = lambda d: [dict(a) for a in d.get("arcs") or []]          # (avant : l'opposé jeté)
try:
    e_m = mod(S.etat_montant(soudure="deux"), "arcs/+", "1")
    chk("mutation : « + arc » qui jette l'opposé → le contrôle 9 (d) le voit", len([el for el in S.SM._cas(e_m)["params"]["elements"] if LB.est_actif(el)]) == 2)
finally:
    S.SE._arcs_poses = vrais_poses
vrai_ou = SP._ou_arc
SP._ou_arc = lambda cas, res, ang: "sur " + SP._axe_global(cas, res, ang)
try:
    chk("mutation : « sur » devant un angle → le contrôle 9 (e) le voit",
        "sur à 45°" in SP.texte(*calc(mod(S.etat_montant(soudure="arc"), "arcs/0/centre", "45")), "S1"))
finally:
    SP._ou_arc = vrai_ou
vrai_arrondi = SP._arrondi
SP._arrondi = lambda x, nd: f"{x:.{nd}f}"                     # l'arrondi de l'écriture binaire
try:
    chk("mutation : l'arrondi binaire → le contrôle 9 (f) le voit (+10,887)", "Mz,G +10,887 kN·m" in plat(rendu(CAS["dessus et dessous"])["resultat"]))
finally:
    SP._arrondi = vrai_arrondi
vraie_reserve = NC.ligne_reserve
NC.ligne_reserve = lambda c: f"{'Non conforme' if c['etat'] == 'depasse' else 'À vérifier'} : {c.get('court') or c['texte']}" + (f" ({c['ref']})" if c.get("ref") else "")
try:
    cm = [t for t, _r in TXA.conclusion_donnees(R_av, False).reserves]
    chk("mutation : la réserve écrite comme avant (deux fois « à vérifier », deux fois la référence) → le contrôle 9 (g) le voit",
        any(x.count("§4.3.2.2") > 1 for x in cm), cm)
finally:
    NC.ligne_reserve = vraie_reserve
vrai_verifier9 = ET.verifier
ET.verifier = lambda cas, *a, **k: (lambda r: dict(r, critiques=[dict(c, nom=None) for c in r.get("critiques") or []]))(vrai_verifier9(cas, *a, **k))
try:
    chk("mutation : le point sans le nom du moteur → le contrôle 9 (h) le voit", rendu(CAS["C du bureau"])["resume"]["gouvernant"] != "S1 · haut, gauche, bout libre")
finally:
    ET.verifier = vrai_verifier9
ET.verifier = lambda cas, *a, **k: (lambda r: dict(r, elements=[{kk: vv for kk, vv in el.items() if kk != "M_G_integre"} for el in r.get("elements") or []]))(vrai_verifier9(cas, *a, **k))
try:
    chk("mutation : la fiche sans le moment du cordon en G → le contrôle 9 (i) le voit", "M en G" not in rendu(CAS["C du bureau"])["resultat"])
finally:
    ET.verifier = vrai_verifier9
from acier.soudures import configurations as CF9  # noqa: E402
vraie_base = CF9.base_depuis_axe
CF9.base_depuis_axe = lambda axe: {"u": [1.0, 0.0, 0.0], "v": [0.0, 1.0, 0.0], "n": [0.0, 0.0, 1.0]}     # l'axe ignoré
try:
    chk("mutation : l'axe saisi ignoré (toujours « debout ») → le contrôle 9 (j) le voit", calc(libre((1, 0, 0)))[1]["taux_max"] != ON["paroi"])
finally:
    CF9.base_depuis_axe = vraie_base
vraie_main = SCT.main_droite
SCT.main_droite = lambda res: ""
try:
    chk("mutation : la main droite retirée → le contrôle 9 (i) le voit", "Pouce selon +z" not in plat(rendu(CAS["C du bureau"])["resultat"]))
finally:
    SCT.main_droite = vraie_main

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", str(i)[:400])
sys.exit(1 if KO else 0)
