# -*- coding: utf-8 -*-
"""Les ERREURS VOLONTAIRES des suites : un texte du code est changé le temps d'un contrôle, et la suite doit le voir — sinon
elle ne garde rien. Ce n'est pas une suite. Trois façons :

    with muter(SCT, "_cotes_entaille", "0.5 * info[\\"theta\\"]", "info[\\"theta\\"]"):   # une fonction d'un module, sur place
        vu = not controle()

    C = MU.releve()                                   # dans ``controles`` : la liste des (nom, vrai ?, info)
    vus = MU.rouges(controles, modules_changes)       # les contrôles rejoués sur des modules changés

    MU.rejouer(chk, __file__, RACINE, MUTATIONS, TEMOIN, "le moteur recopié", ("saf",), "saf/fondation_grue")

La dernière joue les contrôles RAPIDES de la suite (« --rapide --racine <copie> ») sur une copie du dépôt : les paquets ``copies``
sont copiés, le reste est lié (``lies`` : ces noms-là seulement). Son ``chk`` appelle ``MU.rouge()`` quand un contrôle échoue.

Les deux dernières s'arrêtent au PREMIER contrôle rouge (30/12/2026) : un seul prouve que l'erreur est vue, et une erreur que
rien ne voit se joue, elle, jusqu'au bout.
"""
import concurrent.futures
import contextlib
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap


# ------------------------------------------------------------------ une fonction, sur place
@contextlib.contextmanager
def muter(module, nom: str, ancien: str, nouveau: str):
    """Réécrit ``module.nom`` avec ``ancien`` remplacé par ``nouveau`` (présent exactement une fois), puis le remet."""
    vraie = getattr(module, nom)
    source = textwrap.dedent(inspect.getsource(vraie))
    if source.count(ancien) != 1:
        raise AssertionError(f"mutation de {module.__name__}.{nom} : « {ancien} » attendu une fois, trouvé {source.count(ancien)} fois")
    espace = dict(module.__dict__)
    exec(compile(source.replace(ancien, nouveau), f"<mutation de {module.__name__}.{nom}>", "exec"), espace)
    setattr(module, nom, espace[nom])
    try:
        yield
    finally:
        setattr(module, nom, vraie)


# ------------------------------------------------------------------ dans la suite : ``controles`` rejoué
class _PremierRouge(BaseException):
    """Le contrôle rouge cherché est là (hors de ``Exception`` : aucun contrôle ne l'attrape au passage)."""


class _Releve(list):
    """Les (nom, vrai ?, info) d'une suite ; sous ``rouges``, le contrôle rouge cherché arrête le relevé."""
    cherche = None

    def append(self, controle):
        super().append(controle)
        if _Releve.cherche is not None and not controle[1] and controle[0].startswith(_Releve.cherche):
            raise _PremierRouge(controle[0])


def releve():
    return _Releve()


def rouges(controles, *args, attendu: str = ""):
    """[le premier contrôle rouge dont le nom commence par ``attendu``] ; à défaut tous les rouges, ou []."""
    _Releve.cherche = attendu
    try:
        return [nom for nom, vrai, *_ in controles(*args) if not vrai]
    except _PremierRouge as e:
        return [e.args[0]]
    finally:
        _Releve.cherche = None


# ------------------------------------------------------------------ sur une copie du dépôt : les contrôles rapides rejoués
_ARRET = "STAB_PREMIER_ROUGE"
_IGNORES = (".git", ".temoin_tests", "__pycache__", "node_modules")


def rouge():
    """Un contrôle vient d'échouer : dans une copie, la suite s'arrête là (code 1)."""
    if os.environ.get(_ARRET):
        sys.exit(1)


def _jouer(suite, racine, copies, lies, chemin, ancien, nouveau):
    """(le texte est là, une fois ; le code de sortie des contrôles rapides) sur une copie où ``ancien`` est remplacé ; le paquet du
    fichier visé est toujours copié, jamais lié."""
    copies = {*copies, os.path.normpath(chemin).split(os.sep)[0]}
    with tempfile.TemporaryDirectory() as tmp:
        for nom in lies or os.listdir(racine):
            if nom not in _IGNORES and nom not in copies:
                os.symlink(os.path.join(racine, nom), os.path.join(tmp, nom))
        for paquet in copies:
            shutil.copytree(os.path.join(racine, paquet), os.path.join(tmp, paquet), ignore=shutil.ignore_patterns("__pycache__"))
        cible = os.path.join(tmp, chemin)
        with open(cible, encoding="utf-8") as fh:
            source = fh.read()
        if source.count(ancien) != 1:
            return False, None
        with open(cible, "w", encoding="utf-8") as fh:
            fh.write(source.replace(ancien, nouveau))
        p = subprocess.run([sys.executable, os.path.abspath(suite), "--rapide", "--racine", tmp], capture_output=True, text=True,
                           cwd=racine, env={**os.environ, _ARRET: "1"})
        return True, p.returncode


def rejouer(chk, suite, racine, mutations, temoin, quoi, copies, dossier="", lies=None, de_front=1):
    """Le témoin (la copie sans rien changer passe), puis chaque mutation (fichier, ancien, nouveau, nom) : un contrôle rougit.
    ``de_front`` : les copies jouées en même temps (MUTATIONS_PARALLELES le remplace)."""
    def jouer(m):
        return _jouer(suite, racine, copies, lies, os.path.join(dossier, m[0]), m[1], m[2])
    trouve, code = jouer(temoin)
    chk(f"témoin : {quoi} sans rien changer passe les contrôles rapides", trouve and code == 0, code)
    n = max(1, int(os.environ.get("MUTATIONS_PARALLELES", de_front))) if de_front > 1 else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        for (fichier, _, _, nom), (trouve, code) in zip(mutations, pool.map(jouer, mutations)):
            chk(f"mutation « {nom} » ({fichier}) : un contrôle rougit", trouve and code == 1,
                "texte absent ou répété" if not trouve else f"code {code} : AUCUN contrôle ne rougit")
