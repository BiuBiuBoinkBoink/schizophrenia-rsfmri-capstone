from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.verify_dpabi_outputs import main


def test_missing_output_report_uses_requested_subject(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        main(tmp_path, subject="A99990003")

    message = str(error.value)
    assert "A99990003" in message
    assert "A99990004" not in message
