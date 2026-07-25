import json
import unittest
from pathlib import Path

from app.risk_tags import build_risk_tag_catalog, load_risk_tag_source


STATIC_RISK_TAG_PATH = Path(__file__).resolve().parents[1] / "static" / "risk_tags.json"


class RiskTagCatalogTests(unittest.TestCase):
    def test_risk_tag_source_matches_attachment_sheet_2_boundaries(self):
        payload = load_risk_tag_source()
        tags = payload["risk_tags"]

        self.assertEqual(payload["source_sheet"], "风险标签")
        self.assertEqual(len(tags), 135)
        self.assertEqual(tags[26]["source_row"], 28)
        self.assertEqual(tags[26]["risk_tag"], "其他")
        self.assertEqual(tags[26]["source_type"], "官方提供")
        self.assertEqual(tags[27]["source_row"], 29)
        self.assertEqual(tags[27]["risk_tag"], "代签名违规")
        self.assertEqual(tags[27]["source_type"], "自行补充")
        self.assertEqual(tags[-1]["source_row"], 136)
        self.assertEqual(tags[-1]["risk_tag"], "承保欺诈")

    def test_catalog_adds_source_enum_and_case_coverage(self):
        payload = load_risk_tag_source()
        catalog = build_risk_tag_catalog(
            payload,
            related_case_counts={"欺骗投保人": 96, "代签名违规": 2},
            case_count=500,
        )

        self.assertEqual(catalog["total"], 135)
        self.assertEqual(catalog["official_count"], 27)
        self.assertEqual(catalog["supplemental_count"], 108)
        self.assertEqual(catalog["category_count"], 12)
        self.assertEqual(catalog["tags"][0]["source_type"], "官方提供")
        self.assertEqual(catalog["tags"][0]["related_case_count"], 96)
        self.assertEqual(catalog["tags"][0]["coverage_pct"], 19.2)
        self.assertEqual(catalog["tags"][27]["source_type"], "自行补充")
        self.assertTrue(catalog["tags"][27]["is_supplemental"])

    def test_static_fallback_contains_complete_catalog(self):
        fallback = json.loads(STATIC_RISK_TAG_PATH.read_text(encoding="utf-8"))

        self.assertEqual(fallback["total"], 135)
        self.assertEqual(fallback["official_count"], 27)
        self.assertEqual(fallback["supplemental_count"], 108)
        self.assertEqual(len(fallback["tags"]), 135)
        self.assertEqual(fallback["tags"][0]["risk_tag"], "欺骗投保人")
        self.assertEqual(fallback["tags"][-1]["risk_tag"], "承保欺诈")


if __name__ == "__main__":
    unittest.main()
