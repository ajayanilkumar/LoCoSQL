from locosql.state import analyze, restated

SCHEMA = {"sales": ["id", "region", "year", "amount", "category"], "employees": ["id", "role", "office", "salary"]}


def test_dependency_threads_and_return():
    utts = ["Show sales in the West region.", "Only 2024.", "Which of these were over 500?",
            "Nice, thanks!", "Switch to employees: who are the managers?", "Show their salary.",
            "Back to those sales: what is the total amount?"]
    sqls = ["SELECT * FROM sales WHERE region = 'West'",
            "SELECT * FROM sales WHERE region = 'West' AND year = 2024",
            "SELECT * FROM sales WHERE region = 'West' AND year = 2024 AND amount > 500",
            None,
            "SELECT * FROM employees WHERE role = 'Manager'",
            "SELECT salary FROM employees WHERE role = 'Manager'",
            "SELECT SUM(amount) FROM sales WHERE region = 'West' AND year = 2024 AND amount > 500"]
    s = analyze(utts, sqls, SCHEMA)
    assert not s[3].is_sql
    assert s[1].required == {"where:sales.region = 'west'": 0}
    assert set(s[2].required) == {"where:sales.region = 'west'", "where:sales.year = 2024"}
    assert s[4].switch and not s[4].is_return and not s[4].context_dependent
    assert s[5].required == {"where:employees.role = 'manager'": 4}
    assert s[6].is_return and s[6].return_distance == 4
    # region introduced at turn 0, year at 1, amount at 2 -> distances 6, 5, 4
    assert sorted(s[6].distances) == [4, 5, 6] and s[6].lookback == 4


def test_restated():
    assert restated("where:sales.region = 'west'", "Show West region sales")
    assert not restated("where:sales.region = 'west'", "Show those again")
    assert restated("group:sales.category", "group by category")
