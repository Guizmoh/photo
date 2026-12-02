"""L'interface locale : import des photos, parcours des dossiers, apercus.

Cette partie n'avait aucun test, et c'est pourtant par la que passe un
utilisateur qui n'ouvre jamais un terminal. Le bouton « Ouvrir » ne savait
que relire un chemin tape a la main, et il n'existait ni glisser-deposer ni
selecteur de fichiers : impossible d'importer une photo.
"""

import json
import os
import socket
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import synth
from naturaw import webui


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), webui.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_file(url, path, name=None):
    data = open(path, "rb").read()
    from urllib.parse import quote
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("X-Nom-Fichier", quote(name or os.path.basename(path)))
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_page_offers_import_before_anything_else():
    page = open(webui.PAGE, encoding="utf-8").read()
    assert 'id="drop"' in page and "Glissez vos photos" in page
    assert 'id="picker"' in page and 'type="file"' in page
    assert "/api/televerser" in page
    assert "dragenter" in page and "drop" in page
    assert 'id="direrr"' in page          # les erreurs de chemin sont visibles


def test_defaults_carry_what_the_page_needs(server):
    d = get(server + "/api/defauts")
    assert d["version"]
    assert os.path.isdir(d["dossier"])
    assert d["raccourcis"] and all(os.path.isdir(r["chemin"]) for r in d["raccourcis"])
    assert d["sortie_defaut"]
    assert ".cr2" in d["extensions"] and ".jpg" in d["extensions"]


def test_browsing_a_missing_folder_says_so(server):
    try:
        get(server + "/api/parcourir?dir=/chemin/qui/nexiste/pas")
        pytest.fail("un dossier inexistant doit etre signale")
    except urllib.error.HTTPError as exc:
        assert exc.code == 404
        assert "introuvable" in json.loads(exc.read().decode("utf-8"))["erreur"]


def test_browsing_lists_photos(server, tmp_path):
    scene = synth.architecture(120, 180)
    synth.write_dng(str(tmp_path / "a.dng"), scene)
    (tmp_path / "note.txt").write_text("pas une photo", encoding="utf-8")
    (tmp_path / "sous-dossier").mkdir()
    d = get(server + "/api/parcourir?dir=" + str(tmp_path))
    noms = [f["nom"] for f in d["fichiers"]]
    assert "a.dng" in noms and "note.txt" not in noms
    assert "sous-dossier" in d["dossiers"]
    assert d["fichiers"][0]["raw"] is True


def test_dropped_photo_is_received_and_processable(server, tmp_path):
    source = str(tmp_path / "depot.dng")
    synth.write_dng(source, synth.architecture(200, 300))
    code, res = post_file(server + "/api/televerser", source)
    assert code == 200, res
    assert os.path.isfile(res["chemin"]) and res["raw"] is True
    assert os.path.getsize(res["chemin"]) == os.path.getsize(source)
    # deux fichiers du meme nom ne doivent pas s'ecraser
    code2, res2 = post_file(server + "/api/televerser", source)
    assert code2 == 200 and res2["chemin"] != res["chemin"]
    for path in (res["chemin"], res2["chemin"]):
        os.unlink(path)


def test_unsupported_or_empty_uploads_are_refused(server, tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("bonjour", encoding="utf-8")
    code, res = post_file(server + "/api/televerser", str(text))
    assert code == 400 and "non pris en charge" in res["erreur"]

    vide = tmp_path / "vide.dng"
    vide.write_bytes(b"")
    code, res = post_file(server + "/api/televerser", str(vide))
    assert code == 400

    # un nom qui tente de remonter l'arborescence est ramene a son dernier element
    good = tmp_path / "ok.dng"
    synth.write_dng(str(good), synth.architecture(100, 150))
    code, res = post_file(server + "/api/televerser", str(good),
                          name="../../../evasion.dng")
    assert code == 200
    assert os.path.dirname(res["chemin"]) == webui.UPLOAD_DIR
    os.unlink(res["chemin"])


def test_quick_folders_exist():
    folders = webui.quick_folders()
    assert folders and all(os.path.isdir(f["chemin"]) for f in folders)
    assert any(f["nom"] == "Accueil" for f in folders)


def test_housekeeping_removes_old_uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "UPLOAD_DIR", str(tmp_path))
    vieux = tmp_path / "vieux.dng"
    vieux.write_bytes(b"x")
    os.utime(vieux, (0, 0))
    recent = tmp_path / "recent.dng"
    recent.write_bytes(b"x")
    webui._tidy_uploads()
    assert not vieux.exists() and recent.exists()
