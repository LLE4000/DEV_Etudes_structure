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
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()


def editeurs(d: str) -> dict:
    return {m.group(1): m.group(2) for m in re.finditer(r'<section class="sdr-ed[^"]*" data-sd-ed="(\w+)"[^>]*>(.*?)</section>', d, re.S)}


def champs(h: str) -> list:
    return re.findall(r'<input data-chemin="([^"]+)" data-sd-champ="([^"]+)"[^>]*value="([^"]*)"', h)


def choix(h: str) -> list:
    return [(c, v) for c, v, reste in re.findall(r'<button type="button" data-chemin="([^"]+)"(?: data-sorte="choix")? data-valeur="([^"]*)"([^>]*)>', h)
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
    "montant CHS": "Tube CHS 88,9×4 debout sur platine · soudé tout autour · a 4 · Fx +1 kN à 1 000 du pied · EC3 directionnelle · S235 · t 4 / —",
    "montant, torseur en G": "Tube CHS 88,9×4 debout sur platine · soudé tout autour · a 4 · Fx +1 kN · My +1 kN·m réduite en G · EC3 directionnelle "
                             "· S235 · t 4 / —",
    "montant incliné 30°": "Tube CHS 88,9×4 incliné 30° autour de Y · soudé tout autour · a 4 · Fx +1 kN à 1 000 du pied · EC3 directionnelle "
                           "· S235 · t 4 / —",
    "montant contre paroi": "Tube CHS 88,9×4 contre paroi · soudé tout autour · a 4 · Fx +1 kN à 1 000 du pied · EC3 directionnelle · S235 · t 4 / —",
    "un arc": "Tube CHS 88,9×4 debout sur platine · soudé 40 mm sur +Y · a 4 · Fx +1 kN à 1 000 du pied · EC3 directionnelle · S235 · t 4 / —",
    "deux arcs opposés": "Tube CHS 88,9×4 debout sur platine · soudé 2 × 40 mm opposés, sur ±X · a 4 · Fx +1 kN à 1 000 du pied "
                         "· EC3 directionnelle · S235 · t 4 / —",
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
    chk(f"{nom} : résumé = écran = soudures_phrase.texte", r["resume"]["phrase"] == phrase_ecran(r["donnees"])
        == SP.texte(e["cas"][e["actif"]], ET.verifier(e["cas"][e["actif"]]), e["cas"][e["actif"]].get("nom") or ""), r["resume"]["phrase"])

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

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", str(i)[:400])
sys.exit(1 if KO else 0)
