# -*- coding: utf-8 -*-
"""La GRILLE de 240 états du garde-corps et sa note PDF (acier/garde_corps/note.py, le générateur validé, celui de
l'écran Streamlit ET du site).

La grille : 5 types × 3 formes × « Cumuler qh et qv » non/oui × 4 fixations × 2 méthodes, le reste par défaut (les
saisies de l'écran du site, api_web/garde_corps.modifier). C'est celle de la relecture du 09/11/2026 : 86 de ses 240
états débordaient de leurs deux pages même en taille serrée (docs/site/DEFAUTS_STREAMLIT.md).

LA RÉFÉRENCE FIGÉE (``tests/ref_note_garde_corps_grille.json``) : pour chaque état, la note du générateur tel qu'il
était le 09/11/2026 (commit e4c173c), son nombre de pages, l'empreinte SHA-256 du texte de chaque page (pdftotext
-layout) et les débordements qu'il relevait. Un texte changé VOLONTAIREMENT depuis est un ÉCART NOMMÉ (``ECARTS_NOMMES``,
avec sa raison) : (a) refait la note avec l'ancien morceau remis et retrouve l'empreinte d'avant ; une écriture des
formules changée VOLONTAIREMENT dans le moteur partagé (``acier/substitution.py``) est une ÉCRITURE NOMMÉE
(``ECRITURES_NOMMEES``), son ancienne phrase remise de même (``tests/mutation_source.muter``). Elle s'écrit UNE fois,
avec le générateur d'avant :

    python3 tests/test_note_garde_corps_grille.py --geler

Ce que la suite prouve :

- (a) les états qui TENAIENT dans leurs deux pages donnent EXACTEMENT la même note qu'avant : même nombre de pages, le
  texte de chaque page identique (empreinte) ;
- (b) CHACUN des 240 états donne une note COMPLÈTE, sans refus : aucune colonne ne déborde plus (le relevé du
  générateur, ``derniers_avertissements``, est vide — c'est lui qui fait refuser la note par le site) ; une note qui
  débordait a une page 3 de suite (et une seule), les autres en restent à deux pages ; et RIEN n'est perdu en route :
  pour chaque état qui reporte des blocs, un espion relève le CONTENU que le générateur pose sur les pages du document
  (titres de blocs et leurs taux, libellés de groupes, lignes d'hypothèses, paragraphes, chaque formule et son
  résultat, chaque tableau, chaque dessin) — la note avec sa page de suite pose EXACTEMENT le même contenu que l'ancienne
  mise en page en deux pages (qui le posait tout entier, mais en partie sous le cadre, sur la conclusion, sous le
  cartouche ou hors de la page) : rien de perdu, rien de doublé ; et le texte du PDF (pdftotext) porte chaque titre de
  bloc et chaque résultat de formule ;
- les ÉCARTS NOMMÉS sont ÉTROITS : chacun est un morceau exact (ancien → neuf) qui figure UNE fois, dans SA section
  de ``methode.py`` et nulle part ailleurs ; remis, il doit redonner l'empreinte d'avant au bit près — toute autre
  différence reste rouge ;
- MUTATIONS : un générateur qui oublie de poser un bloc reporté en page 3, ou qui ne reporte rien (l'ancienne
  conduite), fait rougir (b) ; un texte de méthode changé sans être nommé (dans la même phrase, dans le morceau nommé
  lui-même, dans une autre section) fait rougir (a), par la comparaison même de la suite.

La référence ne se regèle pas avec l'outil (``--geler``) : il refuse d'écraser le fichier, et refait avec le générateur
d'aujourd'hui (celui de la page de suite), il n'écrirait plus aucun débordement — la partition « tenaient / débordaient »
du 09/11, sur laquelle (a) et (b) reposent, serait perdue. D'où les écarts nommés.

    python3 tests/test_note_garde_corps_grille.py
"""
import collections
import contextlib
import copy
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mutation_source import muter  # noqa: E402
from acier import substitution as SUB  # noqa: E402
from acier.garde_corps import methode as MT  # noqa: E402
from acier.garde_corps import note as NT  # noqa: E402
from api_web import garde_corps as G  # noqa: E402
from ndc_pdf import data as ndc_data  # noqa: E402
from ndc_pdf import kit as KIT  # noqa: E402
from ndc_pdf import riche as RI  # noqa: E402

REF = os.path.join(RACINE, "tests", "ref_note_garde_corps_grille.json")
TYPES = ("barreaudage", "lisses", "panneau", "main_courante", "murale")
FORMES = ("droite", "L", "U")
CUMUL = (False, True)
FIXATIONS = ("platine", "laterale", "soudee", "scellee")
METHODES = ("els", "eurocode")
# une identification fixe (la date du jour changerait le texte de la note chaque jour)
INFOS = {"nom_projet": "Grille", "partie": "Garde-corps", "indice": "A", "date": "09/11/2026"}

OK, KO = [], []

# ÉCARTS NOMMÉS : les textes changés VOLONTAIREMENT depuis la référence du 09/11/2026, chacun avec sa raison — (titre de la
# section de methode.py, morceau d'aujourd'hui, morceau d'avant, raison). La référence ne se réécrit pas (elle vient du
# générateur d'avant la page de suite, le seul qui relevait les débordements) : pour (a), la note d'un état qui tenait et
# dont l'empreinte a bougé est refaite avec l'ANCIEN morceau remis le temps de la comparaison — l'empreinte d'avant doit
# revenir au bit près, donc rien d'autre n'a changé. Le texte d'aujourd'hui a son propre contrôle.
ECARTS_NOMMES = [
    ("Vérification à l'ELS",
     "dérivées de la nuance et de l'épaisseur de chaque pièce (tableau 3.3 ANB ; 3.8 et 3.10 ANB pour les tubes) : "
     "σ_adm = f_y/1,5 (156,7 N/mm² pour le S235 jusqu'à 16 mm)",
     "dérivées de la nuance : σ_adm = f_y/1,5 (156,7 N/mm² pour le S235)",
     "lot A, 2e passe (S6) : σ_adm dépend de la nuance ET de l'épaisseur de chaque pièce — tests/test_garde_corps_note.py"),
    ("Eurocode (ELU)",
     "Charges × γ_Q = 1,5 ;",
     "Charges × γ_Q = 1.5 ;",
     "lot B (brief v12 § 19.2) : γ_Q écrit avec la virgule décimale — tests/test_note_garde_corps_grille.py (mutations)"),
]
# ÉCRITURES NOMMÉES : les changements VOLONTAIRES de l'écriture PARTAGÉE des formules (acier/substitution.py) depuis la
# référence — (fonction, phrase d'aujourd'hui, phrase d'avant, raison). Comme un écart nommé, (a) refait la note avec
# l'ancienne phrase remise (tests/mutation_source.muter : présente UNE fois, sinon l'écart n'est pas étroit) et
# l'empreinte d'avant doit revenir au bit près.
# (NA4 5/7, 13/12/2026 — le harnais SUIT NA4 4/7 : la règle n'a plus qu'UNE écriture, ``substitution.parentheses``,
#  que ``numerique`` applique à toute sa forme ; l'écriture d'avant c770ac5 est ``numerique`` sans elle)
ECRITURES_NOMMEES = [
    ("numerique",
     "return parentheses(_habiller(_IDENT.sub(rep, t), True))",
     "return _habiller(_IDENT.sub(rep, t), True)",
     "c770ac5 (12/12/2026) : un terme négatif élevé à une puissance s'écrit entre parenthèses — la soudure C8 de la "
     "platine latérale écrivait « √(0² + −2,377² + 125,4²) », qui se lit −(2,377²) ; une écriture depuis NA4 4/7"),
]


class EcartIntrouvable(Exception):
    """Un écart nommé dont le morceau d'aujourd'hui ne figure pas UNE fois, dans SA section et nulle part ailleurs."""


def etroit(sections, titre: str, neuf: str, ancien: str) -> str:
    """Pourquoi l'écart nommé (titre, neuf, ancien) n'est pas ÉTROIT dans ``sections`` ; « » s'il l'est : sa section existe
    (titre exact), le morceau d'aujourd'hui y figure une fois et nulle part ailleurs, l'ancien n'y figure plus."""
    secs = [x for x in sections if x["titre"] == titre]
    if len(secs) != 1:
        return f"section « {titre} » : {len(secs)} trouvée(s)"
    ici = sum(p.count(neuf) for p in secs[0]["paragraphes"])
    partout = sum(p.count(neuf) for x in sections for p in x["paragraphes"])
    if ici != 1 or partout != 1:
        return f"« {neuf[:50]}… » : {ici} fois dans « {titre} », {partout} fois en tout"
    if ancien == neuf or any(ancien in p for x in sections for p in x["paragraphes"]):
        return f"l'ancien morceau de « {titre} » est encore dans le texte"
    return ""


@contextlib.contextmanager
def anciens_textes(ecarts=None):
    """Les sections de méthode avec l'ANCIEN morceau de chaque écart nommé (le temps d'une comparaison à la référence) ;
    un écart qui n'est pas étroit lève ``EcartIntrouvable`` (rien n'est remis)."""
    vrai = MT.SECTIONS
    sections = copy.deepcopy(vrai)
    for titre, neuf, ancien, _ in (ECARTS_NOMMES if ecarts is None else ecarts):
        pourquoi = etroit(sections, titre, neuf, ancien)
        if pourquoi:
            raise EcartIntrouvable(pourquoi)
        sec = next(x for x in sections if x["titre"] == titre)
        sec["paragraphes"] = [p.replace(neuf, ancien) for p in sec["paragraphes"]]
    MT.SECTIONS = sections
    try:
        with contextlib.ExitStack() as pile:
            for nom, neuf, ancien, _ in ECRITURES_NOMMEES:
                try:
                    pile.enter_context(muter(SUB, nom, neuf, ancien))
                except AssertionError as x:
                    raise EcartIntrouvable(str(x))
            yield
    finally:
        MT.SECTIONS = vrai


def comparer_a(e, r, emp):
    """(a) pour un état qui TENAIT : None si sa note est celle de la référence (pages, empreinte de chaque page) ; « nommé »
    si elle ne l'est qu'une fois les écarts NOMMÉS remis (l'empreinte d'avant revient au bit près) ; sinon l'écart."""
    if emp["pages"] == r["pages"] and emp["sha"] == r["sha"]:
        return None
    variante = NT.derniere_variante
    try:
        with anciens_textes():
            emp = empreinte(NT.generer_note(e, e["cas"][0], INFOS))
    except EcartIntrouvable as x:
        return ("écart nommé qui n'est pas étroit", str(x))
    finally:
        NT.derniere_variante = variante
    if emp["pages"] != r["pages"] or emp["sha"] != r["sha"]:
        return (emp["pages"], r["pages"], [i + 1 for i, (a, b) in enumerate(zip(emp["sha"], r["sha"])) if a != b])
    return "nommé"


@contextlib.contextmanager
def texte_mute(titre: str, avant: str, apres: str):
    """Une MUTATION du texte de ``methode.py`` (un écart NON nommé) : dans la section ``titre``, « avant » (une fois) → « après »."""
    vrai = MT.SECTIONS
    sections = copy.deepcopy(vrai)
    sec = next(x for x in sections if x["titre"] == titre)
    if sum(p.count(avant) for p in sec["paragraphes"]) != 1:
        raise AssertionError(f"mutation périmée : « {avant} » dans « {titre} »")
    sec["paragraphes"] = [p.replace(avant, apres) for p in sec["paragraphes"]]
    MT.SECTIONS = sections
    try:
        yield
    finally:
        MT.SECTIONS = vrai


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def grille():
    """Les 240 états : (clé lisible, état de la note du site)."""
    for t, f, cu, fx, m in itertools.product(TYPES, FORMES, CUMUL, FIXATIONS, METHODES):
        e = G.nouvel_etat()
        # la référence a été figée quand un garde-corps neuf s'appelait « Garde-corps 1 » (il s'appelle G1 depuis le
        # 11/11/2026, api_web/garde_corps.NOM_DEFAUT) : la note imprime ce nom, la grille le garde tel qu'il était
        e["cas"][0]["nom"] = "Garde-corps 1"
        for ch, v in ((["type"], t), (["geometrie", "forme"], f), (["charges", "cumul"], cu), (["fixation", "type"], fx),
                      (["methode", "mode"], m)):
            msg = G.modifier(e, ch, v)
            assert msg is None, (t, f, cu, fx, m, ch, msg)
        yield f"{t} · {f} · {'cumul' if cu else 'séparées'} · {fx} · {m}", G.normaliser(e)


def textes(octets: bytes):
    """Le texte de chaque page (pdftotext -layout)."""
    p = subprocess.run(["pdftotext", "-layout", "-", "-"], input=octets, capture_output=True, check=True)
    return p.stdout.decode("utf-8").split("\f")[:-1]


def empreinte(octets: bytes) -> dict:
    tx = textes(octets)
    return {"pages": len(tx), "sha": [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in tx]}


# ------------------------------------------------------------------ l'espion du contenu posé
def dessin(scene) -> tuple:
    """Ce qu'un dessin MONTRE : sa description et les mots de ses textes (triés, sans les « · »). (lot DH, étape 4, P9,
    22/12/2026 — le harnais suit) l'espion le reconnaissait à son objet (``id``) : depuis K1.5, la note redessine la vue
    en plan et la section à la taille IMPRIMÉE de leurs textes, pour la zone où elles se posent — un objet neuf par mise
    en page, le même dessin ; ses textes peuvent changer de place (une rangée, la légende à gauche), pas de mots.
    (étape 5, E2, 23/12/2026 — le harnais suit) toutes les vues sont composées à l'échelle de leur place : une cote s'y écrit
    « H = 1100 » ou « H 1100 », une chaîne d'entraxes « 800 800 800 » ou « 3 × 800 » selon la place qu'elle a — ce qu'elle
    MONTRE est l'ensemble de ses mots, sans le signe égal ni le compte des intervalles égaux."""
    mots = set()

    def visite(p):
        if isinstance(p, dict):
            if p.get("t") == "text" and p.get("txt"):
                mots.update(w for w in re.sub(r"^\d+ × (?=\d+(?:,\d+)?$)", "", str(p["txt"])).split() if w not in ("·", "="))
            for v in p.values():
                if isinstance(v, (list, dict)):
                    visite(v)
        elif isinstance(p, (list, tuple)):
            for q in p:
                visite(q)
    visite([scene.corps, scene.cotes, scene.cartouche])
    return scene.aria, tuple(sorted(mots))


class Espion:
    """Relève le CONTENU que le générateur pose sur les pages d'un document ``cible`` (pas sur un brouillon) : un
    élément par appel des briques de contenu, sans ce qui dépend de la place (largeurs, positions)."""

    def __init__(self):
        self.cible, self.journal, self.vrais = None, [], []

    def _sur(self, mod, nom, cle, methode=False):
        vrai = getattr(mod, nom)
        self.vrais.append((mod, nom, vrai))
        esp = self

        if methode:
            def f(obj, d, *a, **k):
                if d is esp.cible:
                    esp.journal.append((nom,) + cle(*a, **k))
                return vrai(obj, d, *a, **k)
        else:
            def f(d, *a, **k):
                if d is esp.cible:
                    esp.journal.append((nom,) + cle(*a, **k))
                return vrai(d, *a, **k)
        setattr(mod, nom, f)

    def __enter__(self):
        self._sur(NT.Note, "titre", lambda fr, txt, taux=None: (txt, None if taux is None else round(taux, 9)), methode=True)
        self._sur(NT.Note, "etiquette", lambda fr, txt: (txt,), methode=True)
        self._sur(NT.Note, "ligne_hyp", lambda fr, label, val, col=None: (label, val), methode=True)
        self._sur(RI, "paragraphe", lambda fr, s, *a, **k: (s,))
        self._sur(RI, "formule_calee", lambda fr, parts, res, *a, **k: (tuple(parts), res))
        self._sur(KIT, "table", lambda fr, cols, lignes, *a, **k: (tuple(c[0] for c in cols), repr(lignes), repr(k.get("note"))))
        self._sur(NT, "peindre_scene", lambda scene, *a, **k: dessin(scene))
        return self

    def __exit__(self, *exc):
        for mod, nom, vrai in reversed(self.vrais):
            setattr(mod, nom, vrai)

    def poser(self, calc, doc_meta, k, reports):
        """Le contenu posé par ``poser`` (les pages d'un cas) dans un document neuf, et les débordements."""
        fd, ch = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        try:
            d = KIT.Doc(ch, NT.A4L)
            self.cible, self.journal = d, []
            w = NT.poser(d, calc, doc_meta, k, reports)
            self.cible = None
            return collections.Counter(self.journal), w, d.n
        finally:
            os.remove(ch)


def plat(t: str) -> str:
    """Un texte sans blancs (les titres espacés lettre à lettre, les fines insécables) : pour y chercher un libellé."""
    return re.sub(r"\s+", "", t)


def resultat_texte(res: str) -> str:
    """Le résultat d'une formule (« \\res{0,45 \\t{kN}} ») tel que le PDF l'écrit, sans blancs."""
    return plat(re.sub(r"\\[a-zA-Z]+\{|[{}$\\]", "", res))


def complet(calc, doc_meta, k, reports, octets_note) -> list:
    """Les écarts de (b) pour un état qui reporte des blocs : le contenu de la note avec sa page de suite contre celui
    de l'ancienne mise en page (deux pages, rien de reporté), puis les titres et résultats dans le texte du PDF."""
    with Espion() as esp:
        neuf, w_neuf, n_neuf = esp.poser(calc, doc_meta, k, reports)
        ancien, _w, n_ancien = esp.poser(calc, doc_meta, k, ())
    out = []
    if w_neuf:
        out.append(("débordements", w_neuf))
    if n_ancien != 2 or n_neuf != 3:
        out.append(("pages", n_ancien, n_neuf))
    if neuf != ancien:
        out.append(("contenu", "perdu", list((ancien - neuf).items())[:3], "doublé", list((neuf - ancien).items())[:3]))
    texte = plat("".join(textes(octets_note)))
    for (nom, *args), n in neuf.items():
        if nom == "titre":
            cherche = plat(args[0].replace("…", ""))[:18]
        elif nom == "formule_calee" and args[1]:
            cherche = resultat_texte(args[1])
        else:
            continue
        if cherche and texte.count(cherche) < (1 if nom == "titre" else n):
            out.append(("absent du PDF", nom, cherche))
    return out


def geler():
    if os.path.exists(REF):
        print(f"{os.path.relpath(REF, RACINE)} existe : la référence ne se réécrit pas (la retirer d'abord, en le disant).")
        return 1
    out = {}
    for cle, e in grille():
        octets = NT.generer_note(e, e["cas"][0], INFOS)
        out[cle] = {**empreinte(octets), "variante": NT.derniere_variante, "debordements": list(NT.derniers_avertissements)}
    with open(REF, "w", encoding="utf-8") as f:
        json.dump({"_": "Note du garde-corps, générateur du 09/11/2026 (commit e4c173c) : pages, empreinte SHA-256 du texte "
                        "de chaque page (pdftotext -layout), variante retenue, débordements relevés — tests/test_note_garde_corps_grille.py",
                   "infos": INFOS, "etats": out}, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    print(f"{len(out)} états figés, {sum(1 for v in out.values() if v['debordements'])} débordaient")
    return 0


def deux_pages(calc, doc_meta, chemin) -> list:
    """L'ANCIENNE conduite (celle du générateur du 09/11/2026, qui a figé la référence) : la taille normale, puis serrée,
    rien en page de suite — les débordements de la dernière variante essayée ; [] si une variante tient."""
    warn = []
    for k_, _nom in NT.VARIANTES:
        warn = NT._essai(calc, doc_meta, k_, chemin)
        if not warn:
            return []
    return list(warn)


def regeler(raison: str) -> int:
    """Le regel de la référence après un changement VOLONTAIRE du calcul ou du contenu de la note (audit du 28/11/2026 :
    la fixation de chaque montant, la charge Q et la pression q_r jusqu'aux montants, le déversement des barreaux plats… —
    les nombres de presque toutes les notes de la grille changent). ``--geler`` ne sait pas le faire (il refait la référence
    avec le générateur d'aujourd'hui, qui ne déborde plus) ; ici, pour chaque état, la partition « tenait / débordait » est
    refaite par l'ANCIENNE conduite (``deux_pages`` : deux pages, rien en page de suite — comme le 09/11), et l'empreinte de
    ceux qui tiennent est prise avec les ANCIENS textes des écarts nommés remis (``anciens_textes``) : (a) et (b) restent ce
    qu'elles étaient, sur le contenu d'aujourd'hui. La raison, la date et les états qui changent de côté sont écrits dans la
    référence (« regels »).

        python3 tests/test_note_garde_corps_grille.py --regeler "raison"
    """
    with open(REF, encoding="utf-8") as f:
        ref = json.load(f)
    fd, ch = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    neuf, bascules, n_emp = {}, {"tenait → débordait": [], "débordait → tenait": []}, 0
    try:
        for cle, e in grille():
            doc_meta = ndc_data.construire_doc(INFOS, date_defaut=datetime.today().strftime("%d/%m/%Y"))
            doc_meta["titre"] = "Note de calcul — garde-corps"
            warn = deux_pages(NT.Calcul(e, e["cas"][0]), doc_meta, ch)
            avant = ref["etats"].get(cle) or {}
            if bool(warn) != bool(avant.get("debordements")):
                bascules["tenait → débordait" if warn else "débordait → tenait"].append(cle)
            if warn:
                neuf[cle] = {**{k: avant[k] for k in ("pages", "sha") if k in avant}, "variante": NT.derniere_variante, "debordements": warn}
                continue
            variante = NT.derniere_variante
            with anciens_textes():
                emp = empreinte(NT.generer_note(e, e["cas"][0], INFOS))
            NT.derniere_variante = variante
            n_emp += emp != {k: avant.get(k) for k in ("pages", "sha")}
            neuf[cle] = {**emp, "variante": variante, "debordements": []}
    finally:
        os.remove(ch)
    ref["etats"] = neuf
    ref.setdefault("regels", []).append({"date": datetime.today().strftime("%Y-%m-%d"), "raison": raison, "empreintes_changees": n_emp,
                                         "tenaient": sum(1 for v in neuf.values() if not v["debordements"]), **{k: v for k, v in bascules.items()}})
    with open(REF, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    print(f"regel : {n_emp} empreintes changées ; {len(bascules['tenait → débordait'])} états débordent désormais, "
          f"{len(bascules['débordait → tenait'])} tiennent désormais ; {ref['regels'][-1]['tenaient']} tiennent")
    return 0


def main():
    with open(REF, encoding="utf-8") as f:
        ref = json.load(f)
    chk("la référence figée porte les 240 états de la grille, avec l'identification fixe de la suite",
        len(ref["etats"]) == 240 and ref["infos"] == INFOS, (len(ref["etats"]), ref["infos"]))
    tenaient = {k for k, v in ref["etats"].items() if not v["debordements"]}
    print(f"--   référence : {len(tenaient)} états tenaient dans leurs deux pages, {240 - len(tenaient)} débordaient")
    t0 = time.time()
    ecarts_a, ecarts_b, suites, n_b, nommes = [], [], collections.Counter(), 0, 0
    for cle, e in grille():
        octets = NT.generer_note(e, e["cas"][0], INFOS)
        warn, reports = list(NT.derniers_avertissements), NT.derniers_reports
        emp = empreinte(octets)
        r = ref["etats"].get(cle)
        if r is None:
            ecarts_a.append((cle, "absent de la référence"))
            continue
        if cle in tenaient:
            verdict = comparer_a(e, r, emp)             # les écarts NOMMÉS remis : l'empreinte d'avant doit revenir
            if verdict == "nommé":
                nommes += 1
            elif verdict is not None:
                ecarts_a.append((cle,) + tuple(verdict))
        # (b) aucune colonne ne déborde ; une page de suite pour (et seulement pour) ce qui débordait
        if warn:
            ecarts_b.append((cle, "déborde encore", warn))
        if (cle in tenaient) == bool(reports) or emp["pages"] != (3 if reports else 2):
            ecarts_b.append((cle, "page de suite", emp["pages"], reports))
        if reports:
            n_b += 1
            suites[tuple(sorted(f"page {c[0]}, colonne {c[1] + 1} : {b}" for c, b in reports))] += 1
            doc_meta = ndc_data.construire_doc(INFOS, date_defaut=datetime.today().strftime("%d/%m/%Y"))
            doc_meta["titre"] = "Note de calcul — garde-corps"
            calc = NT.Calcul(e, e["cas"][0])
            k = dict((nom, kk) for kk, nom in NT.VARIANTES)[NT.derniere_variante]
            ecarts_b += [(cle,) + x for x in complet(calc, doc_meta, k, reports, octets)]
    print(f"--   {240} notes faites en {time.time() - t0:.0f} s ; {nommes} états qui tenaient ne diffèrent de la référence que par les "
          f"écarts nommés ({' ; '.join(x[3] for x in ECARTS_NOMMES + ECRITURES_NOMMEES)})")
    chk(f"(a) les {len(tenaient)} états qui tenaient donnent EXACTEMENT la note d'avant (pages, texte de chaque page), aux seuls écarts "
        "NOMMÉS près (l'ancien texte remis, l'empreinte d'avant revient)",
        # (audit du 28/11/2026 — le harnais suit) 154 → 147 : le bloc ancrage s'allonge (une ligne par pièce, la soudure
        # C8 d'un plat d'angle, les refus de fixation) ; 8 états débordent désormais, 1 tient désormais (clé « regels »)
        # (lot DH, étape 3, 18/12/2026 — le harnais suit) 147 → 145 : LA règle des coupures replie autrement le texte
        # riche de presque toutes les notes (145 empreintes), et le bandeau « — gouverne » replié pousse le récapitulatif
        # de deux notes « murale · droite · cumul · … · eurocode » en page 3 (clé « regels »)
        # (lot DH, étape 4, P9, 22/12/2026 — le harnais suit) 145 → 147 : le bandeau « — gouverne » COURT (reliquat 23)
        # ramène ces deux notes dans leurs deux pages ; les désignations écrites « RHS 50×30×3 » (K4.7) changent les 147
        # empreintes (clé « regels »)
        # (second audit du 23/12/2026, la platine et ses ancrages — la suite suit) 147 → 152 : le bloc ANCRAGE écrit ses lignes
        # neuves et en gagne d'autres (« (service) », trois lignes courtes à mi-colonne) : cinq notes de barreaudage tiennent
        # désormais, aucune ne déborde de plus (clé « regels »)
        # (les trois parts réunies et relues, 24/12/2026 — la suite suit) 152 → 153 : 6 des 240 états de la part « charges » (147) reviennent
        # dans leurs deux pages, aucun n'en sort ; les lignes du levier ne s'écrivent que là où il agit
        # (réunion de l'étape 5, 26/12/2026 — la suite suit) 153 → 175 : les dessins de la note sont recomposés pour se lire à
        # l'impression (part E1 : l'élévation en grand, le plan en troisième colonne, la coupe A-A en page 2) ; 22 notes en L ou en U,
        # surtout soudées, y regagnent leurs deux pages, aucune n'en sort ; les 175 empreintes changent (écritures de la part E3b).
        # Relu sur « barreaudage · L · séparées · soudee · els », texte et images des deux notes : rien n'a disparu que les deux
        # légendes de charges redites sous les dessins (leurs valeurs sont au tableau des charges) et la tête de la page 3
        not ecarts_a and len(tenaient) == 175, ecarts_a[:4])
    for s, n in sorted(suites.items(), key=lambda x: -x[1]):
        print(f"--   page de suite ({n} états) : {' ; '.join(s)}")
    chk(f"(b) les 240 états ont une note complète, sans refus : aucune colonne ne déborde ; les {n_b} qui débordaient ont une "
        "page 3 de suite, qui pose EXACTEMENT le contenu de l'ancienne mise en page (rien de perdu, rien de doublé), titres "
        "et résultats de formules dans le texte du PDF",
        not ecarts_b and n_b == 240 - len(tenaient), ecarts_b[:4])

    # les écarts nommés sont ÉTROITS : un morceau exact, une fois, dans SA section et nulle part ailleurs
    pourquoi = [etroit(MT.SECTIONS, t, neuf, ancien) for t, neuf, ancien, _ in ECARTS_NOMMES]
    chk(f"les {len(ECARTS_NOMMES)} écart(s) nommé(s) sont étroits : chaque morceau d'aujourd'hui figure UNE fois, dans SA section "
        "et nulle part ailleurs, et l'ancien n'est plus dans le texte", not any(pourquoi), pourquoi)

    # MUTATIONS : (a) reste strict malgré les écarts nommés — un texte de méthode changé SANS être nommé fait rougir la
    # comparaison même de la suite (comparer_a) sur un état ELS qui tenait : dans la même phrase que l'écart nommé, dans le
    # morceau nommé lui-même (il n'est plus exact), dans une autre section
    cle_els = "barreaudage · droite · séparées · platine · els"
    e_els = dict(grille())[cle_els]
    r_els = ref["etats"][cle_els]
    emp_els = empreinte(NT.generer_note(e_els, e_els["cas"][0], INFOS))
    vert = comparer_a(e_els, r_els, emp_els)
    mutations = [("Vérification à l'ELS", ", τ_adm = σ_adm/√3 (", ", τ_adm = σ_adm / √3 ("),
                 ("Vérification à l'ELS", "pour le S235 jusqu'à 16 mm)", "pour le S235 jusqu'à 40 mm)"),
                 ("Modèle", "Montant principal : console encastrée en pied", "Montant principal : console ENCASTRÉE en pied")]
    verdicts = []
    for titre, avant, apres in mutations:
        with texte_mute(titre, avant, apres):
            verdicts.append(comparer_a(e_els, r_els, empreinte(NT.generer_note(e_els, e_els["cas"][0], INFOS))))
    chk("mutation « un écart NON nommé » (la phrase de l'écart, le morceau nommé lui-même, une autre section) : (a) rougit par sa "
        "propre comparaison ; sans mutation, l'état ne diffère que par l'écart nommé",
        vert == "nommé" and emp_els["sha"] != r_els["sha"] and all(v not in (None, "nommé") for v in verdicts), (vert, verdicts))
    # lot B : la même preuve pour l'écart nommé de la page 2 des notes EUROCODE (« γ_Q = 1,5 ») — un état Eurocode qui
    # tenait ne diffère de la référence que par lui ; un changement NON nommé à côté (même phrase, morceau nommé, autre
    # section) fait rougir (a)
    # (audit du 28/11/2026 — le harnais suit) l'état Eurocode par défaut (« … · platine · eurocode ») ne tient plus en deux
    # pages (son bloc ancrage déborde de 16 pt : le déversement des barreaux, GC-13, allonge la colonne) — la preuve se fait
    # sur l'état voisin qui tient encore, le même garde-corps soudé sur son plat
    cle_ec = "barreaudage · droite · séparées · soudee · eurocode"
    e_ec = dict(grille())[cle_ec]
    r_ec = ref["etats"][cle_ec]
    emp_ec = empreinte(NT.generer_note(e_ec, e_ec["cas"][0], INFOS))
    vert_ec = comparer_a(e_ec, r_ec, emp_ec)
    verdicts_ec = []
    for titre, avant, apres in [("Eurocode (ELU)", "σ_Ed ≤ f_y/γ_M0 (élastique, W_el)", "σ_Ed ≤ f_y/γ_M0 (élastique)"),
                                ("Eurocode (ELU)", "Charges × γ_Q = 1,5 ;", "Charges × γ_Q = 1,50 ;"),
                                ("Modèle", "Montant principal : console encastrée en pied", "Montant principal : console ENCASTRÉE en pied")]:
        with texte_mute(titre, avant, apres):
            verdicts_ec.append(comparer_a(e_ec, r_ec, empreinte(NT.generer_note(e_ec, e_ec["cas"][0], INFOS))))
    chk("mutation « un écart NON nommé » à côté de « γ_Q = 1,5 » (même phrase, morceau nommé, autre section) : (a) rougit ; "
        "sans mutation, l'état Eurocode ne diffère que par l'écart nommé",
        vert_ec == "nommé" and emp_ec["sha"] != r_ec["sha"] and all(v not in (None, "nommé") for v in verdicts_ec),
        (vert_ec, verdicts_ec))

    # MUTATIONS : (b) doit rougir
    e = dict(grille())["barreaudage · U · cumul · platine · eurocode"]
    doc_meta = ndc_data.construire_doc(INFOS, date_defaut="")
    calc = NT.Calcul(e, e["cas"][0])
    fd, ch = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    try:
        k, _nom, reports, _w = NT.mise_en_page(calc, doc_meta, ch)
        with open(ch, "rb") as f:
            octets = f.read()
        vrai = NT.Suite.construire

        def oublie(self, d, echelle):                # la page 3 posée sans son dernier bloc
            self.blocs = self.blocs[:-1]
            return vrai(self, d, echelle)
        NT.Suite.construire = oublie
        try:
            rouge = complet(calc, doc_meta, k, reports, octets)
        finally:
            NT.Suite.construire = vrai
        chk("mutation « un bloc reporté oublié en page 3 » : (b) rougit (contenu perdu)", any(x[0] == "contenu" for x in rouge), rouge)
        vrai_m = NT.mise_en_page

        def ancienne(calc_, doc_, chemin):           # la boucle d'avant : les deux tailles, rien en page de suite
            for k_, nom_ in NT.VARIANTES:
                w_ = NT._essai(calc_, doc_, k_, chemin)
                if not w_:
                    break
            return k_, nom_, (), w_
        NT.mise_en_page = ancienne
        try:
            NT.generer_note(e, e["cas"][0], INFOS)
            rouge = list(NT.derniers_avertissements)
        finally:
            NT.mise_en_page = vrai_m
        chk("mutation « rien ne part en page de suite » (l'ancienne conduite) : (b) rougit (débordements relevés)", bool(rouge), rouge)
    finally:
        os.remove(ch)

    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:300])
    return 1 if KO else 0


if __name__ == "__main__":
    if "--regeler" in sys.argv:
        i = sys.argv.index("--regeler")
        if i + 1 >= len(sys.argv) or not sys.argv[i + 1].strip():
            sys.exit("--regeler demande sa raison : --regeler \"raison\"")
        sys.exit(regeler(sys.argv[i + 1]))
    sys.exit(geler() if "--geler" in sys.argv else main())
