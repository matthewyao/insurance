import sqlite3

from app import competition


def test_case_library_returns_total_page_and_violation_detail(tmp_path, monkeypatch):
    database_path = tmp_path / "cases.db"
    with sqlite3.connect(database_path) as conn:
        conn.execute(
            """
            CREATE TABLE cases (
                external_id TEXT,
                title TEXT,
                organization TEXT,
                regulator TEXT,
                region TEXT,
                violation_type TEXT,
                tags TEXT,
                penalty_amount REAL,
                penalty_action TEXT,
                content TEXT,
                source_file TEXT
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO cases VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    f"C{index:03d}",
                    f"案例 {index}",
                    f"机构 {index}",
                    "北京监管局",
                    "",
                    "销售误导",
                    "销售误导",
                    None,
                    "罚款10万元",
                    (
                        f"案例编号：C{index:03d}\n"
                        f"违规行为：第 {index} 条违规行为，涉及金额20万元\n"
                        "处罚内容：罚款10万元\n"
                        f"案例摘要：第 {index} 条案例摘要\n"
                        "营销相关性：8"
                    ),
                    f"F{index:03d}",
                )
                for index in range(1, 26)
            ],
        )

    def connect_test_database():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(competition, "connect", connect_test_database)

    page = competition.list_competition_cases(limit=20, offset=20)

    assert page["total"] == 25
    assert len(page["items"]) == 5
    assert page["items"][0]["external_id"] == "C021"
    assert page["items"][0]["region"] == "北京市"
    assert page["items"][0]["case_amount_wan"] == 20
    assert page["items"][0]["penalty_amount_wan"] == 10
    assert page["items"][0]["case_summary"] == "第 21 条案例摘要"
    assert page["items"][0]["violation_behavior"] == "第 21 条违规行为，涉及金额20万元"
    assert "content" not in page["items"][0]


def test_case_library_total_respects_search_filters(tmp_path, monkeypatch):
    database_path = tmp_path / "cases.db"
    with sqlite3.connect(database_path) as conn:
        conn.execute(
            """
            CREATE TABLE cases (
                external_id TEXT,
                title TEXT,
                organization TEXT,
                regulator TEXT,
                region TEXT,
                violation_type TEXT,
                tags TEXT,
                penalty_amount REAL,
                penalty_action TEXT,
                content TEXT,
                source_file TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO cases VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("C001", "案例一", "甲公司", "北京监管局", "", "销售误导", "销售误导", None, "罚款", "违规行为：夸大收益", "F001"),
                ("C002", "案例二", "乙公司", "上海监管局", "", "合同外利益", "赠送利益", None, "警告", "违规行为：赠送礼品", "F002"),
            ],
        )

    def connect_test_database():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(competition, "connect", connect_test_database)

    result = competition.list_competition_cases(limit=20, query="上海监管局")

    assert result["total"] == 1
    assert [item["external_id"] for item in result["items"]] == ["C002"]


def test_case_library_amount_and_region_extractors():
    assert competition.extract_case_amount_wan("累计金额47.86万元") == 47.86
    assert competition.extract_case_amount_wan("涉及金额2448866元") == 244.8866
    assert competition.extract_penalty_amount_wan("罚款30万元；并罚款10万") == 40
    assert competition.infer_case_region("", "中国银保监会重庆监管局", "") == "重庆市"
