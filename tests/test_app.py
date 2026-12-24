"""Uji aplikasi web Tahap 8 (rancangan docs/desain_aplikasi.md, T1 sampai T7).

Memakai indeks produksi dan ambang terkunci. Tidak ada pemanggilan jaringan.
"""
import pytest

from app.app import PANJANG_MAKS, app


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_t1_old_routes_still_200(client):
    for url in ["/", "/search?q=gempa+maluku", "/document/0", "/api/search?q=banjir"]:
        assert client.get(url).status_code == 200


def test_t2_tanya_without_question_shows_form_only(client):
    r = client.get("/tanya")
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and 'name="q"' in html and "<h2>Jawaban</h2>" not in html


def test_t3_answerable_question_has_citation_and_matching_source(client):
    html = client.get("/tanya?q=polisi+di+Riau+sabu").get_data(as_text=True)
    assert "<h2>Jawaban</h2>" in html and "[1]" in html and "<h3>Sumber jawaban</h3>" in html


def test_t4_out_of_corpus_question_is_refused(client):
    html = client.get("/tanya?q=harga+bitcoin+hari+ini").get_data(as_text=True)
    assert "Tidak dapat dijawab" in html and "<h2>Jawaban</h2>" not in html


def test_t5_api_json_for_answerable_and_refused(client):
    ok = client.get("/api/tanya?q=polisi+di+Riau+sabu").get_json()
    assert ok["ditolak"] is False and ok["jawaban"] and ok["sumber"]
    assert {b["nomor"] for b in ok["jawaban"]} <= {s["nomor"] for s in ok["sumber"]}
    no = client.get("/api/tanya?q=harga+bitcoin+hari+ini").get_json()
    assert no["ditolak"] is True and no["jawaban"] == [] and no["alasan"]


def test_t6_long_input_is_truncated(client):
    panjang = "polisi " * 100
    r = client.get("/tanya", query_string={"q": panjang})
    assert r.status_code == 200 and "dipotong" in r.get_data(as_text=True)
    j = client.get("/api/tanya", query_string={"q": panjang}).get_json()
    assert j["dipotong"] is True and len(j["pertanyaan"]) == PANJANG_MAKS


def test_t7_html_in_input_is_escaped(client):
    html = client.get("/tanya", query_string={"q": "<script>x</script>"}).get_data(as_text=True)
    assert "<script>x</script>" not in html and "&lt;script&gt;" in html


def test_t8_cited_sources_separated_from_other_similar_articles(client):
    html = client.get("/tanya?q=polisi+di+Riau+sabu").get_data(as_text=True)
    assert "<h3>Sumber jawaban</h3>" in html and "<h3>Artikel lain yang mirip</h3>" in html
    bagian_jawaban = html.split("<h3>Sumber jawaban</h3>")[1].split("<h3>Artikel lain yang mirip</h3>")[0]
    bagian_lain = html.split("<h3>Artikel lain yang mirip</h3>")[1]
    assert "[1] " in bagian_jawaban and "[1] " not in bagian_lain
    j = client.get("/api/tanya?q=polisi+di+Riau+sabu").get_json()
    dikutip = {b["nomor"] for b in j["jawaban"]}
    assert all(s["dikutip"] == (s["nomor"] in dikutip) for s in j["sumber"])
