import io
import zipfile

from bank_deposito.bootstrap import extract_dataset_csv


def test_extract_dataset_from_nested_uci_zip():
    csv_bytes = b'"age";"y"\n42;"yes"\n'
    inner_buffer = io.BytesIO()
    with zipfile.ZipFile(inner_buffer, "w") as inner:
        inner.writestr("bank-additional/bank-additional-full.csv", csv_bytes)
    outer_buffer = io.BytesIO()
    with zipfile.ZipFile(outer_buffer, "w") as outer:
        outer.writestr("bank-additional.zip", inner_buffer.getvalue())
    assert extract_dataset_csv(outer_buffer.getvalue()) == csv_bytes
