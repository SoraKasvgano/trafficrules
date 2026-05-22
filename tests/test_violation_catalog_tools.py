from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from trafficrules.violation_catalog import ViolationCatalog
from trafficrules.violation_catalog_tools import build_catalog_from_icauto_html, parse_icauto_violation_codes


HTML = """
<table>
<tr><th>代码</th><th>违法行为</th><th>扣分</th><th>罚款</th><th>处罚</th></tr>
<tr><td class="center"><a>1230</a></td><td>机动车违反禁止标线指示的</td><td>1</td><td>200</td><td></td></tr>
<tr><td class="center"><a>1302</a></td><td>机动车不按交通信号灯规定通行的</td><td>6</td><td>200</td><td></td></tr>
<tr><td class="center"><a>1024</a></td><td>在没有交通信号灯的交叉路口未依次交替通行的</td><td>0</td><td>100</td><td></td></tr>
<tr><td class="center"><a>6023</a></td><td>驾驶机动车在城市快速路上不按规定车道行驶的</td><td>3</td><td>200</td><td></td></tr>
</table>
"""


class ViolationCatalogToolsTest(unittest.TestCase):
    def test_parse_icauto_rows_and_infer_tags(self) -> None:
        codes = parse_icauto_violation_codes(HTML)
        by_code = {item.code: item for item in codes}

        self.assertIn("1230", by_code)
        self.assertEqual(by_code["1230"].points, 1)
        self.assertEqual(by_code["1230"].fine, 200)
        self.assertIn("crossing_solid_line", by_code["1230"].behavior_tags)
        self.assertIn("red_light_crossing", by_code["1302"].behavior_tags)
        self.assertNotIn("red_light_crossing", by_code["1024"].behavior_tags)
        self.assertIn("urban_expressway_wrong_lane", by_code["6023"].behavior_tags)

    def test_build_catalog_loads_with_existing_catalog_class(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            html_path = root / "icauto.html"
            output = root / "violation_codes_full.json"
            html_path.write_text(HTML, encoding="utf-8")

            build_catalog_from_icauto_html(html_path, output)

            raw = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(raw["codes"]), 4)
            catalog = ViolationCatalog.load(output)
            matches = catalog.match_behavior_tags(["red_light_crossing"])
            self.assertEqual(matches[0].code, "1302")


if __name__ == "__main__":
    unittest.main()
