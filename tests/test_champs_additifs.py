# -*- coding: utf-8 -*-
"""LES CHAMPS ADDITIFS des briques partagées (lot DH, étape 4, tête — T3 ; décision du bureau du 19/12/2026).

Trois briques que plusieurs modules partagent reçoivent un champ FACULTATIF, posé une fois, avant que les parts de l'étape
ne le remplissent — chacun SANS EFFET tant qu'on ne le remplit pas :
(a) ``api_web/commun.selecteur`` : un ``libelle`` par ligne — ce que la ligne ÉCRIT (la désignation à la française,
    ``acier.profiles.designation.ecrite``) ; ``data-choix`` garde la CLÉ (« CHS 60.3x2.5 ») ;
(b) la bande des efforts de ``api_web/etabli_compact.entete`` : une valeur déjà ÉCRITE (un texte, « 125,125 », une saisie
    relue telle que saisie), posée telle quelle ;
(c) ``dim`` et ``tag`` du kit de dessin des doubles cornières (``…/doubles_cornieres/schemas.Feuille``) : ``d["ecrit"]``,
    la valeur déjà écrite d'une cote (« 4,125 »).

1. SANS le champ, la sortie est celle de cd0250f À L'OCTET : l'empreinte sha256 de chaque échantillon (sélecteurs, en-têtes,
   cotes et étiquette d'une feuille) est figée ici, mesurée sur cd0250f (fin de l'étape 3).
2. AVEC le champ, un cas chacun : le texte écrit se lit, la clé reste (sélecteur), le texte est échappé (bande), la cote et
   l'étiquette portent la valeur écrite.
3. Mutations : une brique qui changerait sa sortie sans le champ rougit (1) ; un libellé posé dans data-choix rougit (2).

    /usr/bin/python3.12 tests/test_champs_additifs.py
"""
import hashlib
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier.assemblages.poutre_poutre.doubles_cornieres import schemas as K  # noqa: E402
from acier.profiles.designation import ecrite  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import etabli_compact as E  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:2000]))


def h(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- les échantillons (les mêmes qu'à cd0250f)
LIGNES = [
    {"nom": "CHS 60.3x2.5", "col": "3,56", "taux": 101, "niveau": "r", "cur": False, "opt": False, "prop": "A = 4,54 cm²"},
    {"nom": "CHS 76.1x3", "col": "5,41", "taux": 87, "niveau": "p", "cur": True, "opt": False, "prop": "A = 6,89 cm²"},
    {"nom": "CHS 88.9x4", "col": "8,38", "taux": 64, "niveau": "p", "cur": False, "opt": True, "prop": "A = 10,7 cm²"},
    {"nom": "L 120x120x15", "col": "26,6", "taux": None, "niveau": "c", "cur": False, "opt": False, "etat": "exclue", "inactif": True},
]
BANDES = [[("N", "Ed", 500.0, "kN"), ("M", "y,Ed", 28.125, "kN·m"), ("V", "z,Ed", 3.125, "kN", 3)], None, [("R", "", 35.125, "kN")]]
DIMS = [dict(id="a", side="T", a=0.0, b=200.0, o1=0.0, o2=0.0, sym="a", val=200.125, key="a", lvl=1, calc=False),
        dict(id="b", side="B", a=10.0, b=14.0, o1=120.0, o2=120.0, sym="e1", val=4.125, key=None, lvl=1, calc=True, out="lo"),
        dict(id="c", side="L", a=0.0, b=120.0, o1=0.0, o2=0.0, sym="", val=120.0, key=None, lvl=1, calc=False),
        dict(id="d", side="R", a=30.0, b=36.0, o1=200.0, o2=200.0, sym="p1", val=6.5, key="p1", lvl=1, calc=False)]
TAG = dict(id="t", sym="a", val=4.125, lvl=1)


def selecteurs(lignes):
    return [C.selecteur("profil", "Profilé", "CHS", "<b>filtres</b>", lignes, 1, "kg/m"),
            C.selecteur("x", "T", "S", "", lignes[:2], 0, "kg/m", etoile="", pastille=""),
            C.selecteur("v", "T", "S", "", [], 0, "kg/m", vide="")]


def entetes(bandes):
    return [E.entete("Barre", "HEA 200 · S235", ["L = 4,00 m"], b, legende="vue") for b in bandes]


def feuille(dims, tag):
    S = K.Feuille({"x1": 0.0, "x2": 200.0, "y1": 0.0, "y2": 120.0}, 10.0, K.Options())
    for d in dims:
        S.dim(dict(d))
    S.tag(50.0, 60.0, dict(tag))
    return S


def kit(dims, tag):
    return json.dumps(feuille(dims, tag).g, sort_keys=True, ensure_ascii=False, default=str)


# les empreintes mesurées sur cd0250f (fin de l'étape 3), avant que les champs existent
AVANT = {
    "selecteur": ["eaa61e8ed601a28eb1ca4ebe3f5cafca15f4cfe28aae0665937a3f1a0eedde23",
                  "b88eae3246cee7dda2f65a914fa2c361cda45dc896bca5b5873bdde585bb81e3",
                  "b76244306a40f3b5f716a43930e1c8c851d8a448ebbc4051558e1f8d2fee0f85"],
    "entete": ["05dadd924efb1020c995bfee5edc87f8bac7435bf0da078812b8ffdb65ea4717",
               "11918384c23ec11c9bc72e045b7e52af155c8927f06769164b320470cc6640f8",
               "42f710752bdeb802e7642609c88a41934b8f3958a0faa16e914fbb31d7d4f16b"],
    "kit": "3c129d5b78e030dabf8ed021021d5e07dbcf41c2cd55ca4cabfabce764eb7820",
}

# ---------------------------------------------------------------- 1. sans le champ : l'octet de cd0250f
print("1 · sans le champ, la sortie de cd0250f à l'octet")
chk("(a) commun.selecteur sans « libelle » : les 3 sélecteurs d'échantillon écrivent les octets de cd0250f",
    [h(t) for t in selecteurs(LIGNES)] == AVANT["selecteur"], [h(t) for t in selecteurs(LIGNES)])
chk("(b) etabli_compact.entete sans valeur écrite : les 3 en-têtes (bande à une décimale, à trois, sans bande) écrivent les "
    "octets de cd0250f", [h(t) for t in entetes(BANDES)] == AVANT["entete"], [h(t) for t in entetes(BANDES)])
chk("(c) le kit sans « ecrit » : 4 cotes (haut, bas hors du segment, gauche sans symbole, droite) et une étiquette, les "
    "octets de cd0250f", h(kit(DIMS, TAG)) == AVANT["kit"], h(kit(DIMS, TAG)))

# ---------------------------------------------------------------- 2. avec le champ : un cas chacun
print("\n2 · avec le champ")
avec = [dict(r, libelle=ecrite(r["nom"])) if r["nom"].startswith("CHS 6") or r["nom"].startswith("L ") else r for r in LIGNES]
s = selecteurs(avec)[0]
noms = re.findall(r'<span class="nm">([^<]*)</span>', s)
choix = re.findall(r'data-choix="([^"]*)"', s)
chk("(a) une ligne avec « libelle » écrit le libellé (« CHS 60,3×2,5 », « L 120×120×15 ») et garde la CLÉ dans data-choix "
    "(« CHS 60.3x2.5 ») ; une ligne sans lui écrit sa clé (« CHS 76.1x3 »)",
    noms == ["CHS 60,3×2,5", "CHS 76.1x3", "CHS 88.9x4", "L 120×120×15"]
    and choix == ["CHS 60.3x2.5", "CHS 76.1x3", "CHS 88.9x4", "L 120x120x15"], (noms, choix))
b = E.entete("Barre", "HEA 200", [], [("N", "Ed", C.saisie(420.125, 1, 3), "kN"), ("M", "y,Ed", 28.0, "kN·m"), ("V", "", "<1>", "kN")])
vals = re.findall(r"<b>([^<]*)</b>", b.split('class="et-eff"', 1)[1])
chk("(b) la bande pose une valeur déjà écrite telle quelle (« 420,125 », une saisie relue — un nombre y écrivait « 420,1 »), "
    "un nombre garde sa décimale (« 28,0 »), un texte est échappé (« &lt;1&gt; »)", vals == ["420,125", "28,0", "&lt;1&gt;"], vals)
dims_e = [dict(DIMS[0], ecrit=C.saisie(200.125, 0, 3)), dict(DIMS[1], ecrit="4,125")] + DIMS[2:]
S = feuille(dims_e, dict(TAG, ecrit="4,125"))
txts = re.findall(r"'txt': '([^']*)'", str(S.g))
chk("(c) une cote avec « ecrit » écrit la valeur écrite (« a = 200,125 », « e1 4,125 » — f0 écrivait « 200,1 », « 4,1 »), "
    "l'étiquette aussi (« a 4,125 ») ; les autres cotes sont celles d'avant", "a = 200,125" in txts and "e1 4,125" in txts
    and "a 4,125" in txts and "120" in txts and not any(t in txts for t in ("a = 200,1", "e1 4,1", "a 4,1")), txts)

# ---------------------------------------------------------------- 3. mutations
print("\n3 · mutations")
chk("mutation — un sélecteur qui poserait le libellé dans data-choix : la clé se perd (le contrôle 2 a rougirait)",
    re.findall(r'data-choix="([^"]*)"', s.replace('data-choix="CHS 60.3x2.5"', 'data-choix="CHS 60,3×2,5"'))[0] != "CHS 60.3x2.5")
_vraie_val = K.Feuille.valeur
K.Feuille.valeur = staticmethod(lambda d: K.f0(d["val"]) + " ")       # une brique qui change sa sortie SANS le champ
try:
    chk("mutation — le kit qui change sa sortie sans « ecrit » : l'empreinte de cd0250f rougit", h(kit(DIMS, TAG)) != AVANT["kit"])
finally:
    K.Feuille.valeur = _vraie_val
_vraie_vb = E._valeur_bande
E._valeur_bande = lambda v, nd: C.fr(v, 2) if not isinstance(v, str) else v
try:
    chk("mutation — une bande à deux décimales par défaut : l'empreinte de cd0250f rougit", [h(t) for t in entetes(BANDES)] != AVANT["entete"])
finally:
    E._valeur_bande = _vraie_vb

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", str(i)[:300])
sys.exit(1 if KO else 0)
