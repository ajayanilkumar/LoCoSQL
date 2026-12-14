from locosql.atoms import atomize, columns, is_filter, literals
from locosql.db import results_match

SCHEMA = {
    "airlines": ["uid", "airline", "abbreviation", "country"],
    "flights": ["airline", "flightno", "sourceairport", "destairport"],
}


def test_double_quoted_string_is_literal():
    a = atomize('SELECT Country FROM AIRLINES WHERE Airline  =  "JetBlue Airways"', SCHEMA)
    assert a == {"table:airlines", "select:airlines.country", "where:airlines.airline = 'jetblue airways'"}


def test_alias_resolution_and_clauses():
    sql = ("SELECT T1.Country, count(*) AS n FROM airlines AS T1 JOIN flights AS T2 ON T2.Airline = T1.uid "
           "WHERE T2.SourceAirport = 'APG' AND 3 < T2.FlightNo GROUP BY T1.Country HAVING count(*) > 2 "
           "ORDER BY n DESC LIMIT 3")
    a = atomize(sql, SCHEMA)
    assert "join:airlines.uid = flights.airline" in a
    assert "where:flights.sourceairport = 'apg'" in a
    assert "where:flights.flightno > 3" in a          # literal flipped to the right
    assert "group:airlines.country" in a
    assert "having:count(*) > 2" in a
    assert "order:count(*) desc" in a                  # select alias resolved
    assert "limit:3" in a


def test_unqualified_column_resolved_by_schema():
    a = atomize("SELECT country FROM airlines JOIN flights ON uid = airline WHERE sourceairport = 'x'", SCHEMA)
    assert "where:flights.sourceairport = 'x'" in a and "select:airlines.country" in a


def test_equivalent_queries_share_atoms():
    a = atomize("select * from airlines where Country='USA' and uid>5", SCHEMA)
    b = atomize("SELECT * FROM airlines AS a WHERE 5 < a.uid AND a.country = 'usa'", SCHEMA)
    assert a == b


def test_setop_and_subquery():
    a = atomize("SELECT country FROM airlines WHERE uid IN (SELECT airline FROM flights) "
                "UNION SELECT country FROM airlines", SCHEMA)
    assert "setop:union" in a
    assert any(x.startswith("where:airlines.uid in (subquery[") for x in a)


def test_unparseable_and_empty():
    assert atomize("Based on the schema, SELECT", SCHEMA) is None
    assert atomize("", SCHEMA) == set()


def test_helpers():
    atom = "where:sales.region = 'west'"
    assert is_filter(atom) and literals(atom) == ["west"] and columns(atom) == ["sales.region"]
    assert literals("where:sales.amount > 500") == ["500"]


def test_results_match():
    assert results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")])
    assert not results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], order_matters=True)
    assert results_match([(1, "a")], [("a", 1)])                     # column permutation
    assert results_match([(1.00001,)], [(1.0,)])
    assert not results_match([(1,)], [(1,), (1,)])
