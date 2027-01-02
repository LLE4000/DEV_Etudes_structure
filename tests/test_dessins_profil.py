# -*- coding: utf-8 -*-
"""LES DESSINS DU CHOIX DE PROFILÉ, POSÉS PAR LA RÈGLE DE PLACE LIBRE (lot DH, K1.1 ; décisions du 17/12/2026).

1. LE JUGE DES NOTES (``tests/outils_notes/juge_dessins.py``, sur la lecture du PDF : l'encre de chaque lettre) ne trouve
   AUCUN texte de dessin collé, mêlé ou caché dans les notes qui en portaient (les cas du registre ``textes_dessins``
   marqués K1.1, ``tests/donnees/etats_dessins_profil.json``) : « comprimée » sur « 27,71 » (le défaut (4) de la demande
   du 15/12/2026), « L1 = 6,00 m » sur « L2 = 6,00 m », les noms de cas cachés par les fonds des charges (« Permanentes »,
   « Exploitation », « NeigeToiture », « ABCDEFGHIJK0 ») — avec et sans les taux. Les notes sont rendues comme celles du
   corpus (``tests/outils_notes/rendre.py``, relevé des zones allumé).
2. RIEN NE CHANGE APRÈS LE PLACEMENT : le SVG que la note PEINT (la barre, les contraintes dans la section) est, à
   l'octet, celui que le dessin rend avec l'écriture de la note (``note_profil_vues.ecriture_barre``,
   ``ecriture_contraintes``) — ni une taille ni un texte n'y est touché après (la note « harmonisait » après coup) ; et
   aucune unité n'y reste à convertir.
3. LA TABLE DES TAILLES de la note est portée par l'étendue des tailles de l'ÉCRAN (``dessin_profil.etendue_tailles``) :
   elle est celle du dessin de l'écran à la même largeur, sur chaque dessin des contraintes de ces notes.
4. LA MARGE DES NOMS (décision du 17/12/2026, Q-K a) : la marge gauche de la barre se calcule sur le nom de cas le plus
   large à sa taille FINALE, mesuré par la police de l'appelant ; un nom court garde la marge de l'écran (``ML``).
5. L'ÉCRAN : la largeur prudente des textes de l'écran (``dessin_profil.largeur_ecran``) majore Inter (la police système
   du navigateur du harnais) et Arial (Liberation Sans) sur les textes des deux dessins — quand ces polices sont là.

Ses mutations sont jouées dans une copie détachée (le rapport de l'étape) : l'ancien placement remis → § 1 rouge ; la
marge fixe (``ML`` = 78) → § 1 rouge sur les quatre documents des noms cachés ; l'harmonisation après coup → § 2 rouge.

    /usr/bin/python3.12 tests/test_dessins_profil.py            (une minute environ : dix notes rendues et lues)
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import types
import zlib

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from acier.barre import moteur as MO  # noqa: E402
from acier.note_a3.developpement import unites  # noqa: E402
from api_web import dessin_barre as DB  # noqa: E402
from api_web import dessin_profil as DP  # noqa: E402
from api_web import note_profil_a3 as N3  # noqa: E402
from api_web import note_profil_vues as NV  # noqa: E402
from outils_notes import juge_dessins as JD  # noqa: E402
from outils_notes import lecture_pdf as LP  # noqa: E402
from outils_notes import sources as CO  # noqa: E402

OK, KO = [], []


def chk(nom, vrai, info=""):
    (OK if vrai else KO).append((nom, info))
    print(("OK   " if vrai else "KO   ") + nom + ("" if vrai else f"  | {str(info)[:600]}"))


with open(os.path.join(RACINE, "tests", "donnees", "etats_dessins_profil.json"), encoding="utf-8") as fh:
    ETATS = json.load(fh)["etats"]
INFOS = {"nom_projet": "Essai"}
MOTIFS = ("encre commune à deux textes", "textes de dessin collés côte à côte", "textes de dessin collés l'un sur l'autre",
          "étiquette de dessin cachée à plus de 15 %")


# ---------------------------------------------------------------- 1. le juge des notes
def rendus(etats):
    """{identifiant : (pdf, lecture)} des notes de ``etats`` ({nom : état}), avec et sans les taux, rendues comme le corpus
    (un processus neuf, ``outils_notes/rendre.py``)."""
    entrees = {f"essai:profil:{nom}": {"id": f"essai:profil:{nom}", "genre": "profil", "cible": "api_web.note_profil_a3:generer_note",
                                        "a3": True, "args": pickle.dumps(((etat, INFOS), {}), protocol=4), "nom": nom,
                                        "source": "test_dessins_profil.py", "empreinte": None, "origine": None,
                                        "module_appelant": None, "appel": None}
               for nom, etat in etats.items()}
    out = {}
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "entrees.pkl")
        with open(f, "wb") as fh:
            pickle.dump(entrees, fh, protocol=4)
        r = subprocess.run([sys.executable, os.path.join(RACINE, "tests", "outils_notes", "rendre.py"), f, "0", "1", d],
                           capture_output=True, text=True, timeout=1800, cwd=RACINE)
        with open(os.path.join(d, "index_0.json"), encoding="utf-8") as fh:
            index = json.load(fh)
        for ident, meta in sorted(index.items()):
            if meta.get("erreur"):
                out[ident] = (None, meta["erreur"])
                continue
            nom = CO.nom_fichier(ident)
            with open(os.path.join(d, nom + ".pdf"), "rb") as fh:
                pdf = fh.read()
            with open(os.path.join(d, nom + ".rel"), "rb") as fh:
                rel = pickle.loads(zlib.decompress(fh.read()))
            out[ident] = (pdf, LP.lire(pdf, rel))
    return out, r.stderr[-400:]


print("== 1. le juge des notes : aucun texte de dessin collé, mêlé ou caché")
RENDUS, journal = rendus(ETATS)
refus = {i: l_ for i, (p_, l_) in RENDUS.items() if p_ is None}
chk(f"les {len(ETATS)} notes, avec et sans les taux, sont rendues ({len(RENDUS)} documents)",
    len(RENDUS) == 2 * len(ETATS) and not refus, (refus, journal))
FAUTES = {}
for ident, (pdf, lecture) in RENDUS.items():
    if pdf is None:
        continue
    doc = types.SimpleNamespace(lecture=lecture, id=ident, meta={"genre": "profil"})
    FAUTES[ident] = [(m, t, pg) for m, t, pg, _ou in JD.fautes(doc) if m in MOTIFS]
dessins = sum(1 for _p, lecture in RENDUS.values() if lecture for pg in lecture for e in pg["etiquettes"] if e["zone"] == "dessin")
chk(f"le juge lit les dessins ({dessins} textes de dessin) et n'y trouve aucune faute : « comprimée » / « 27,71 », « L1 = 6,00 m » "
    "/ « L2 = 6,00 m », les noms cachés sous les fonds des charges",
    dessins > 100 and not any(FAUTES.values()), {i[13:70]: f_[:4] for i, f_ in FAUTES.items() if f_})
for nom in ETATS:
    f_ = [x for ident, xs in FAUTES.items() if nom in ident for x in xs]
    chk(f"… {nom} : aucune faute (avec et sans les taux)", not f_, f_[:4])


# ---------------------------------------------------------------- 2. rien ne change après le placement
print("== 2. rien ne change après le placement : le SVG peint est celui que le dessin rend avec l'écriture de la note")
PEINTS, VUES, FIGURES = [], [], []
_peindre, _vues, _figure = NV.DessinateurSVG.peindre, NV.vues, NV.figure_contraintes


def peindre(self, d, dz, x, y, w, h):
    PEINTS.append(dz)
    return _peindre(self, d, dz, x, y, w, h)


def vues(el, r):
    VUES.append((el, r))
    return _vues(el, r)


def figure(rv, k, v):
    f = _figure(rv, k, v)
    if f is not None:
        FIGURES.append((rv, k, v))
    return f


NV.DessinateurSVG.peindre, NV.vues, NV.figure_contraintes = peindre, vues, figure
ecarts, n_barres, n_contr = [], 0, 0
try:
    for nom, etat0 in ETATS.items():
        del PEINTS[:], VUES[:], FIGURES[:]
        r = N3.generer_note(etat0, INFOS)
        if not isinstance(r, (bytes, bytearray)) or bytes(r[:5]) != b"%PDF-":
            ecarts.append((nom, "note refusée", str(r)[:120]))
            continue
        # la barre : ce que la note a peint est ce que dessin_barre rend avec l'écriture de la note, pour la barre et le
        # résultat que la note lui a donnés (sa vue, ses méthodes imprimées)
        attendus = {}
        for el, res in VUES:
            if el["mode"] != "chargee":
                continue
            p0 = min(float(t) for t in NV._TAILLE.findall(DB.barre("note_barre", el, res, largeur=NV.LARGEUR_BARRE, legende=False)))
            attendus[id(el)] = (el, res, p0)
        for dz in PEINTS:
            if 'id="note_barre"' not in dz.svg:
                continue
            n_barres += 1
            # (02/01/2027, la suite SUIT : la note demande le moment de service avec celui de calcul, ``service``)
            if not any(dz.svg == DB.barre("note_barre", el, res, largeur=NV.LARGEUR_BARRE, legende=False,
                                          ecriture=NV.ecriture_barre(dz.k, p0), service=True) for el, res, p0 in attendus.values()):
                ecarts.append((nom, "barre", round(dz.k, 4)))
            if unites(dz.svg) != dz.svg:
                ecarts.append((nom, "barre : une unité à convertir"))
        # les contraintes : idem, pour chaque figure que la note a posée
        for rv, k, v in FIGURES:
            s = MO.section_de(rv["barre"])
            volets = NV.avec_valeurs(v, DP.volets_du_bloc(k, v, DP.volets(k, rv["methodes"][k], s)))
            peints = [dz for dz in PEINTS if f'id="note_{k}_{v["id"]}"' in dz.svg]
            if not peints:
                ecarts.append((nom, "contraintes non peintes", v["id"]))
            for dz in peints:
                n_contr += 1
                larg = NV.LARGEUR_CONTRAINTES * dz.plus_petit / dz.fs
                attendu = DP.contraintes(f"note_{k}_{v['id']}", s, volets, larg, hs=NV.HS_PAR_LARGEUR * larg,
                                         ecriture=NV.ecriture_contraintes(volets, larg))
                if dz.svg != attendu:
                    ecarts.append((nom, "contraintes", v["id"]))
                if unites(dz.svg) != dz.svg:
                    ecarts.append((nom, "contraintes : une unité à convertir", v["id"]))
                # 3. la table des tailles : l'étendue de l'écran, à la même largeur
                ecran = DP.contraintes("t", s, volets, larg, hs=NV.HS_PAR_LARGEUR * larg)
                tailles = [float(t) for t in NV._TAILLE.findall(ecran)]
                et = DP.etendue_tailles(volets, larg)
                if (min(tailles), max(tailles)) != (round(et[0], 2), round(et[1], 2)):
                    ecarts.append((nom, "étendue des tailles", v["id"], (min(tailles), max(tailles)), et))
finally:
    NV.DessinateurSVG.peindre, NV.vues, NV.figure_contraintes = _peindre, _vues, _figure
chk(f"la barre ({n_barres} peintes) et les contraintes ({n_contr} dessins) : le SVG peint est, à l'octet, celui que le dessin rend "
    "avec l'écriture de la note (ni une taille ni un texte changé après le placement), sans unité à convertir ; la table des "
    "tailles de la note part de l'étendue du dessin de l'écran", not ecarts and n_barres >= len(ETATS) and n_contr >= 4, ecarts[:6])


# ---------------------------------------------------------------- 4. la marge des noms
print("== 4. la marge des noms : le plus large, à sa taille finale")
el_court = {"cas": [{"nom": "G", "nature": "permanent"}, {"nom": "Q", "nature": "exploitation_A"}]}
el_long = {"cas": [{"nom": "Permanentes", "nature": "permanent"}, {"nom": "Q", "nature": "exploitation_A"}]}
E_note = NV.ecriture_barre(1.3, 9.0)
m_court, m_long, m_note = DB.marge_gauche(el_court), DB.marge_gauche(el_long), DB.marge_gauche(el_long, E_note)
# (02/01/2027, la suite SUIT : dans la note, la demi-pointe de la première flèche s'y ajoute)
attendu_note = DB.X_NOM + NV.largeur_note("Permanentes", 11.5 * 1.3, True) + DB.PL.COTE_A_COTE * 11.5 * 1.3 + DB.POINTE
chk(f"des noms courts gardent la marge de l'écran ({DB.ML:g}) ; « Permanentes » l'élargit à l'écran ({m_long:.1f}) et dans la "
    f"note, mesuré dans SA police à sa taille finale ({m_note:.1f})",
    m_court == DB.ML and m_long > DB.ML and abs(m_note - attendu_note) < 1e-9, (m_court, m_long, m_note, attendu_note))


# ---------------------------------------------------------------- 5. l'écran : une largeur prudente
print("== 5. l'écran : la largeur estimée majore les polices du système")
POLICES = {"Inter": ("/usr/share/fonts/opentype/inter/Inter-Regular.otf", "/usr/share/fonts/opentype/inter/Inter-Bold.otf"),
           "Liberation Sans": ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                               "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")}
TEXTES = [("comprimée", 5.4, False), ("tendue", 5.4, False), ("27,71", 8.0, True), ("σ_adm,d = 95,3", 6.2, True),
          ("f_y/γ_M0 = 223,8", 6.2, True), ("σ_adm/√3 = 55,0", 6.2, True), ("x = 3,125 m", 5.8, False),
          ("Contrainte équivalente", 7.4, True), ("Permanentes", 11.5, True), ("exploitation A", 9.0, False),
          ("ABCDEFGHIJK0", 11.5, True), ("L_1 = 6,00 m", 10.5, False), ("débord 0,125 m", 9.5, False), ("5,125 kN/m", 10.0, True),
          ("12,5 kN·m", 10.0, True), ("N = 50 kN", 9.5, False), ("mmmmwww", 9.0, True), ("ψ = 0,50", 11.0, False)]
try:
    from fontTools.ttLib import TTFont
    lues = {nom: [TTFont(f) for f in fichiers] for nom, fichiers in POLICES.items() if all(os.path.exists(f) for f in fichiers)}
except ImportError:                                                         # pragma: no cover
    lues = {}
if not lues:
    print("     (aucune des polices du système n'est là : contrôle non joué)")
else:
    def largeur_reelle(t, texte, fs):
        cmap, hm, upem = t.getBestCmap(), t["hmtx"].metrics, t["head"].unitsPerEm
        w, i = 0.0, 0
        while i < len(texte):
            if texte[i] == "_":                                             # (un indice, à 0,72 de la taille)
                k = i + 1
                while k < len(texte) and (texte[k].isalnum() or texte[k] == ","):
                    w += hm[cmap[ord(texte[k])]][0] / upem * fs * DP.INDICE
                    k += 1
                i = k
                continue
            w += hm[cmap[ord(texte[i])]][0] / upem * fs
            i += 1
        return w
    sous = [(nom, texte, round(DP.largeur_ecran(texte, fs, g), 1), round(largeur_reelle(ts[1 if g else 0], texte, fs), 1))
            for nom, ts in lues.items() for texte, fs, g in TEXTES
            if DP.largeur_ecran(texte, fs, g) < largeur_reelle(ts[1 if g else 0], texte, fs)]
    chk(f"la largeur estimée de l'écran majore {', '.join(lues)} sur {len(TEXTES)} textes des deux dessins, droits et gras", not sous, sous)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
