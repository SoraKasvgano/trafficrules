from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trafficrules.sample_assets import install_ultralytics_demo_assets


class SampleAssetsTest(unittest.TestCase):
    def test_install_ultralytics_demo_assets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package_dir = root / "ultralytics"
            assets_dir = package_dir / "assets"
            assets_dir.mkdir(parents=True)
            (package_dir / "__init__.py").write_text("", encoding="utf-8")
            (assets_dir / "bus.jpg").write_bytes(b"bus")
            (assets_dir / "zidane.jpg").write_bytes(b"zidane")

            class FakeUltralytics:
                __file__ = str(package_dir / "__init__.py")

            with patch.dict("sys.modules", {"ultralytics": FakeUltralytics}):
                result = install_ultralytics_demo_assets(root / "samples")

            self.assertEqual({path.name for path in result.files}, {"bus.jpg", "zidane.jpg"})
            self.assertTrue((root / "samples" / "bus.jpg").is_file())


if __name__ == "__main__":
    unittest.main()

