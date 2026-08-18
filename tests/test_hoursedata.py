from pathlib import Path

import numpy as np

import hoursedata


class FakeDriver:
    def __init__(self, page_source):
        self.page_source = page_source
        self.requested_url = None

    def get(self, url):
        self.requested_url = url


def test_url_to_file_parses_and_saves_a_racing_row(monkeypatch, tmp_path):
    cells = [
        "1", "unused", "2024/01/01", "unused", "1200", "好快",
        "unused", "unused", "unused", "unused", "unused", "unused",
        "unused", "3", "unused", "123.4", "2",
    ]
    row = "".join(f"<td>{value}</td>" for value in cells)
    html = (
        "<table><tbody>"
        "<tr><td>馬場/跑道/</td><td>馬季</td></tr>"
        f"<tr>{row}</tr>"
        "</tbody></table>"
    )
    driver = FakeDriver(html)
    monkeypatch.setattr(hoursedata.time, "sleep", lambda _seconds: None)
    url = "https://example.test/HorseId=HK_2024_A123"

    hoursedata.url_to_file(url, driver=driver, folder=str(tmp_path))

    output = tmp_path / "2024_A123.npy"
    assert driver.requested_url == url
    assert output.exists()
    parsed = np.load(output)
    assert parsed.shape == (1, 8)
    assert parsed[0].tolist() == [1, 20240101, 1200, 1, 1, 3, 2, 1234]
