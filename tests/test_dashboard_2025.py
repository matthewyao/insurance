import unittest

from app.dashboard import aggregate_dashboard_source, dashboard_stats


class Dashboard2025Tests(unittest.TestCase):
    def test_dashboard_uses_all_2025_excel_records(self):
        dashboard = dashboard_stats()

        self.assertEqual(dashboard["data_year"], 2025)
        self.assertEqual(dashboard["data_record_count"], 2252)
        self.assertEqual(dashboard["cases"], 774)
        self.assertEqual(dashboard["province_covered"], 26)
        self.assertEqual(dashboard["organization_covered"], 892)
        self.assertEqual(dashboard["risk_tag_count"], 24)
        self.assertEqual(dashboard["penalty"]["total_wan"], 19846.47)

        # 一份处罚文件同时覆盖两个省份，因此省份案例计数合计比唯一文件数多 1。
        self.assertEqual(
            sum(item["count"] for item in dashboard["province_distribution"]),
            775,
        )
        self.assertEqual(
            sum(
                sum(series["data"])
                for series in dashboard["penalty_trend"]["series"]
            ),
            210,
        )
        self.assertEqual(
            dashboard["penalty_trend"]["months"],
            [f"{month}月" for month in range(1, 13)],
        )
        self.assertEqual(
            sum(item["value"] for item in dashboard["penalty_type_distribution"]),
            2252,
        )
        self.assertEqual(dashboard["penalty_trend"]["record_count"], 2252)
        self.assertEqual(dashboard["penalty_trend"]["plotted_record_count"], 210)
        self.assertEqual(dashboard["penalty_trend"]["dated_record_count"], 210)
        self.assertEqual(dashboard["penalty_trend"]["undated_record_count"], 2042)

    def test_penalty_amount_deduplicates_multi_tag_rows_only_for_amount(self):
        payload = {
            "data_year": 2025,
            "records": [
                {
                    "file_name": "CASE-1.txt",
                    "province": "北京市",
                    "decision_date": "2025-01-15",
                    "organization": "甲保险公司",
                    "amount_yuan": 10000,
                    "risk_type": "销售误导",
                },
                {
                    "file_name": "CASE-1.txt",
                    "province": "北京市",
                    "decision_date": "2025-01-15",
                    "organization": "甲保险公司",
                    "amount_yuan": 10000,
                    "risk_type": "虚假宣传",
                },
                {
                    "file_name": "CASE-2.txt",
                    "province": "上海市",
                    "decision_date": "2025",
                    "organization": "乙保险公司",
                    "amount_yuan": 5000,
                    "risk_type": "销售误导",
                },
            ],
        }

        dashboard = aggregate_dashboard_source(payload)

        self.assertEqual(dashboard["data_record_count"], 3)
        self.assertEqual(dashboard["cases"], 2)
        self.assertEqual(dashboard["penalty"]["event_count"], 2)
        self.assertEqual(dashboard["penalty"]["total_wan"], 1.5)
        self.assertEqual(dashboard["penalty_trend"]["plotted_record_count"], 2)
        self.assertEqual(
            sum(
                sum(series["data"])
                for series in dashboard["penalty_trend"]["series"]
            ),
            2,
        )
        self.assertEqual(
            dashboard["top_risk_tags"][:2],
            [
                {"target_id": "销售误导", "n": 2},
                {"target_id": "虚假宣传", "n": 1},
            ],
        )


if __name__ == "__main__":
    unittest.main()
