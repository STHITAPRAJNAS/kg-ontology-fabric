"""People ask about genres. The catalog says `lake.Chinook.Genre` and `GenreId`, which keyword search sees as one word each."""
from __future__ import annotations

import pytest

from enterprise_kg_fabric.catalog_ingestor import in_plain_words


@pytest.mark.parametrize(
    ("names", "words"),
    [
        (["lake.Chinook_Sqlite.InvoiceLine"], "lake chinook sqlite invoice line"),
        (["GenreId", "customer_id", "CustomerID", "HTTPStatus"], "genre id, customer id, http status"),
        (["name", "zipCode2"], "name, zip code2"),
        ([], ""),
    ],
)
def test_names_are_written_out_once_in_plain_words(names: list[str], words: str) -> None:
    assert in_plain_words(names) == words
